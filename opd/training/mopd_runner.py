"""One persistent student/optimizer, with one ordered domain per global step."""

import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf

from opd.benchmarks.catalog import CODE_RESPONSE_LENGTH
from opd.method_names import normalize_method_fields
from opd.runtime import configure_paths, configure_mopd_outputs, ray_environment, ray_job_temp_dir
from opd.benchmarks.env_cache import EvaluationEnvCache, evaluation_pool_cpus
from opd.training.schedule import route_for_step, sample_indices, schedule_identity, verify_resume_routes

AGENT_DOMAINS = {"alfworld", "webshop", "searchqa"}


def _is_tpu_mode() -> bool:
    if os.environ.get("OPD_REQUIRE_TPU") == "1":
        return True
    from opd.benchmarks.devices import is_tpu
    return is_tpu()


def verify_resume_identity(saved, current):
    """Permit baseline renames, but reject any other training identity change."""
    if normalize_method_fields(saved) != normalize_method_fields(current):
        raise ValueError("Resume configuration/data identity differs; start a new run for changed data, methods or sampling")


def training_response_lengths(args, routes):
    """Resolve per-domain defaults while retaining the explicit global override."""
    lengths = {}
    for route in routes:
        if route.domain in AGENT_DOMAINS:
            length = args.agent_response_length
        elif args.response_length is not None:
            length = args.response_length
        else:
            length = CODE_RESPONSE_LENGTH if route.domain == "code" else 4096
        lengths[route.domain] = length
    return lengths


def make_config(args, routes):
    from opd.config import build_config
    from opd.training.validation import validation_args, validation_seeds
    from opd.benchmarks.eval_runner import decoding_settings

    configure_mopd_outputs(args)
    legacy = SimpleNamespace(project_root=args.project_root, profile="standard", benchmark="alfworld",
        seed=args.seed, eval_size=1, student=args.student, teacher=routes[0].teacher, reference=getattr(args, "reference", None),
        steps=args.steps, method=args.method, method_option=args.method_option, gpus=args.gpus,
        lr=args.lr, rollout_backend="vllm", gpu_memory_utilization=args.gpu_memory_utilization,
        top_k=args.top_k, plugin=[], command="train", run_name=args.run_name, no_eval=True,
        no_save=args.no_save, resume=None, set=[], response_length=None, max_env_steps=None)
    config = build_config(legacy)
    config.opd_run.run_name = args.run_name
    config.opd_run.output_dir = args.output_dir
    config.trainer.default_local_dir = args.checkpoint_dir
    response_lengths = training_response_lengths(args, routes)
    capacity_response_length = max(response_lengths.values())
    config.data.train_batch_size = args.batch_size
    config.data.max_prompt_length = args.prompt_length
    config.data.max_response_length = capacity_response_length
    config.actor_rollout_ref.rollout.prompt_length = args.prompt_length
    config.actor_rollout_ref.rollout.response_length = capacity_response_length
    config.actor_rollout_ref.rollout.max_model_len = args.prompt_length + capacity_response_length
    config.actor_rollout_ref.rollout.max_num_batched_tokens = 8192
    config.actor_rollout_ref.rollout.n = 1
    config.env.rollout.n = 1
    config.trainer.save_freq = args.save_every
    config.trainer.max_actor_ckpt_to_keep = args.keep_checkpoints
    config.opd_run.resume = args.resume
    config.mopd = {"routes": schedule_identity(routes), "agent_response_length": args.agent_response_length,
                   "prompt_length": args.prompt_length, "response_length": args.response_length,
                   "domain_response_lengths": response_lengths,
                   "batch_size": args.batch_size, "seed": args.seed, "search_url": args.search_url,
                   "max_env_steps_override": args.max_env_steps}
    validation = validation_args(args, routes)
    config.trainer.test_freq = args.val_every if validation else -1
    config.opd_run.eval_after = bool(validation)
    config.mopd.validation = {"enabled": bool(validation), "every": args.val_every if validation else None}
    if validation:
        config.mopd.validation.update({**vars(validation), "benchmark_seeds": validation_seeds(validation.benchmarks),
                                       "benchmark_decoding": {b: decoding_settings(b, validation) for b in validation.benchmarks},
                                       "after_final_update": True, "before_train": False})
        capacity = max(s["max_prompt_length"] + s["response_length"]
                       for s in (decoding_settings(b, validation) for b in validation.benchmarks))
        config.actor_rollout_ref.rollout.max_model_len = max(config.actor_rollout_ref.rollout.max_model_len, capacity)
    from opd.training.native_mopd import configure_native
    configure_native(config, args, routes)
    # Fully resolve before fragments override per-domain prompt/response sizes.
    OmegaConf.resolve(config)
    return config


def run(args, routes):
    import pandas as pd
    import ray
    from verl.protocol import pad_dataproto_to_divisor
    from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
    from verl.utils import hf_tokenizer
    from agent_system.environments import make_envs
    from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
    from opd.benchmarks import build_benchmark_config, prepare_benchmark_data, validate_benchmark_assets
    from opd.benchmarks.datasets import prepare_dataset, sha256
    from opd.models import audit_models
    from opd.training.runner import make_prompt_batch, write_json, json_value, dump_trajectories, episode_metrics
    from opd.training.single_turn import collect_single_turn
    from opd.training.native_mopd import NATIVE_METHODS, preparation_batches, worker_class
    from opd.training.validation import validation_args, should_validate, run_validation

    root = configure_paths(args.project_root)
    tpu = _is_tpu_mode()
    tpu_hosts = int(os.environ.get("MOPD_TPU_NUM_HOSTS", "1")) if tpu else 0
    config = make_config(args, routes)
    native = config.actor_rollout_ref.opd.method in NATIVE_METHODS
    validation = validation_args(args, routes)
    audit = audit_models(config.actor_rollout_ref.model.path, {r.domain: r.teacher for r in routes})
    domain_configs, frames, data_identity = {}, {}, {}
    for route in routes:
        domain = route.domain
        current = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
        if domain in AGENT_DOMAINS:
            fragment = build_benchmark_config(domain, root, profile="standard", seed=args.seed,
                train_batch_size=args.batch_size, val_batch_size=1, search_url=args.search_url, rollout_n=1)
            current = OmegaConf.merge(current, fragment)
            current.data.max_response_length = args.agent_response_length
            if args.max_env_steps is not None:
                current.env.max_steps = args.max_env_steps
            validate_benchmark_assets(domain, root, check_retriever=False, search_url=args.search_url)
            prepare_benchmark_data(domain, root, "standard", seed=args.seed,
                                   train_batch_size=args.batch_size, val_batch_size=1, rollout_n=1)
            path = Path(current.data.train_files)
        else:
            current.data.max_response_length = config.mopd.domain_response_lengths[domain]
            path = prepare_dataset(root, domain, train=True)
        current.actor_rollout_ref.rollout.response_length = current.data.max_response_length
        current.actor_rollout_ref.rollout.prompt_length = current.data.max_prompt_length
        domain_configs[domain] = current
        frames[domain] = pd.read_parquet(path)
        data_identity[domain] = {"path": str(path), "sha256": sha256(path), "rows": len(frames[domain])}
    identity = {"routes": schedule_identity(routes), "data": data_identity,
                "student": config.actor_rollout_ref.model.path,
                "method": config.actor_rollout_ref.opd.method, "method_options": args.method_option, "lr": args.lr,
                "seed": args.seed, "batch_size": args.batch_size,
                "prompt_length": args.prompt_length, "response_length": args.response_length,
                "domain_response_lengths": dict(config.mopd.domain_response_lengths),
                "agent_response_length": args.agent_response_length, "max_env_steps": args.max_env_steps,
                "world_size": tpu_hosts if tpu else args.gpus}
    if native:
        identity["native_mopd"] = OmegaConf.to_container(config.actor_rollout_ref.opd.native_mopd, resolve=True)
        identity["method_config"] = OmegaConf.to_container(config.actor_rollout_ref.opd.method_config, resolve=True)
    elif getattr(args, "reference", None) is not None:
        identity["reference"] = config.actor_rollout_ref.opd.reference_path
    if "searchqa" in domain_configs:
        identity["searchqa_stop"] = list(domain_configs["searchqa"].env.rollout.stop)
    start_step = 0
    if args.resume:
        state = json.loads((Path(args.resume) / "runner.json").read_text())
        verify_resume_routes(state["identity"]["routes"], routes)
        verify_resume_identity(state["identity"], identity)
        saved_config = OmegaConf.load(Path(args.resume) / "run_config.yaml")
        if saved_config.actor_rollout_ref.opd.top_k != args.top_k:
            raise ValueError("Resume distribution top-k differs from the saved training configuration")
        start_step = state["step"]
        if start_step >= args.steps:
            raise ValueError("--steps must exceed the resumed global step")
    output = Path(config.opd_run.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    checkpoints = Path(config.trainer.default_local_dir)
    checkpoints.mkdir(parents=True, exist_ok=True)
    print(f"Run: {config.opd_run.run_name}\nResults: {output}\nCheckpoints: {checkpoints}", flush=True)
    OmegaConf.save(config, output / "config.yaml")
    write_json(output / "model_audit.json", audit)
    write_json(output / "identity.json", identity)
    write_json(output / "status.json", {"status": "running", "pid": os.getpid()})
    env_cache, retriever, ray_owned, workers = {}, None, False, None
    validation_env_cache = EvaluationEnvCache()
    final_step, started, failure = start_step, time.perf_counter(), None
    try:
        if "searchqa" in domain_configs or validation and "searchqa" in validation.benchmarks:
            from opd.training.services import RetrieverService
            retriever = RetrieverService(root, args.search_url, faiss_gpu=not tpu).start()
            if retriever.url != args.search_url:
                args.search_url = retriever.url
                config.mopd.search_url = retriever.url
                if "searchqa" in domain_configs:
                    domain_configs["searchqa"].env.search.search_url = retriever.url
                if validation is not None and hasattr(validation, "search_url"):
                    validation.search_url = retriever.url
        if ray.is_initialized():
            raise RuntimeError("MOPD requires its own Ray session")
        ray_owned = True
        env_cpus = sum((args.batch_size + 1) * .1 for r in routes if r.domain in AGENT_DOMAINS)
        cpus = max(8, int(np.ceil(env_cpus)) + args.gpus + 4)
        if validation and set(validation.benchmarks) & AGENT_DOMAINS:
            from opd.benchmarks.eval_runner import agent_config
            # Both evaluation pools stay resident alongside the training pools.
            cpus = max(32, cpus + evaluation_pool_cpus(
                (b, agent_config(b, validation)) for b in validation.benchmarks if b in {"alfworld", "webshop"}))
        if tpu:
            from opd.training.tpu_worker import tpu_worker_class
            ray_address = os.environ.get("MOPD_TPU_RAY_ADDRESS")
            if ray_address:
                ray.init(address=ray_address, runtime_env={"env_vars": ray_environment()})
                pool = RayResourcePool(process_on_nodes=[1] * tpu_hosts, use_gpu=True, max_colocate_count=1, name_prefix="mopd_")
                cls = RayClassWithInitArgs(ray.remote(tpu_worker_class(config.actor_rollout_ref.opd.method)),
                                           config=config.actor_rollout_ref, role="actor_rollout")
                cls.update_options({"resources": {"TPU_HOST": 1}})
                workers = RayWorkerGroup(resource_pool=pool, ray_cls_with_init=cls, device_name="TPU_HOST")
            else:
                ray.init(address="local", num_cpus=max(32, cpus), num_gpus=0,
                         object_store_memory=8 * 1024**3, include_dashboard=False, _temp_dir=ray_job_temp_dir(),
                         runtime_env={"env_vars": ray_environment()})
                pool = RayResourcePool(process_on_nodes=[1], use_gpu=False, max_colocate_count=1, name_prefix="mopd_")
                cls = RayClassWithInitArgs(ray.remote(tpu_worker_class(config.actor_rollout_ref.opd.method)),
                                           config=config.actor_rollout_ref, role="actor_rollout")
                workers = RayWorkerGroup(resource_pool=pool, ray_cls_with_init=cls, device_name="cpu")
        else:
            ray.init(address="local", num_cpus=cpus, num_gpus=args.gpus,
                     object_store_memory=8 * 1024**3, include_dashboard=False, _temp_dir=ray_job_temp_dir(),
                     runtime_env={"env_vars": ray_environment()})
            pool = RayResourcePool(process_on_nodes=[args.gpus], use_gpu=True, max_colocate_count=1, name_prefix="mopd_")
            cls = RayClassWithInitArgs(ray.remote(worker_class(config.actor_rollout_ref.opd.method)),
                                       config=config.actor_rollout_ref, role="actor_rollout")
            workers = RayWorkerGroup(resource_pool=pool, ray_cls_with_init=cls, device_name="cuda")
        workers.init_model()
        if args.resume:
            workers.load_checkpoint(str(Path(args.resume) / "actor"), del_local_after_load=False)
            if native:
                counts = {path: 0 for path in identity["native_mopd"]["teacher_pool"]}
                for s in range(1, start_step + 1):
                    counts[str(Path(route_for_step(routes, s).teacher).resolve())] += 1
                workers.load_method_state(str(Path(args.resume) / "method_state.pt"), counts)
        tokenizer = hf_tokenizer(config.actor_rollout_ref.model.path)

        def collect(route, step, *, preparing=False):
            domain = route.domain
            current = domain_configs[domain]
            # Separate deterministic streams for prompt sampling and token/env RNG.
            sampling_seed = args.seed + (1000003 if preparing else 0)
            step_seed = int(np.random.SeedSequence([sampling_seed, step, 917]).generate_state(1)[0])
            switch_started = time.perf_counter()
            workers.select_domain(route.teacher, current.data.max_response_length, current.data.max_prompt_length, step_seed)
            switch_seconds = time.perf_counter() - switch_started
            indices = sample_indices(len(frames[domain]), args.batch_size, seed=sampling_seed, step=step,
                                     domain_index=[r.domain for r in routes].index(domain))
            rollout_started = time.perf_counter()
            if domain in AGENT_DOMAINS:
                if domain not in env_cache:
                    env_cache[domain] = make_envs(current)
                env, _ = env_cache[domain]
                if hasattr(env.envs, "seed_training_step"):
                    env.envs.seed_training_step(step_seed)
                collector = TrajectoryCollector(current, tokenizer, processor=None)
                result = collector.multi_turn_loop(make_prompt_batch(frames[domain], indices), workers, env, is_train=True)
                metrics = episode_metrics(result, domain)
                rlen = result.batch["responses"].shape[-1]
                result.batch["response_mask"] = result.batch["attention_mask"][:, -rlen:].clone()
            else:
                result = collect_single_turn(frames[domain], indices, tokenizer, workers, current)
                metrics = {"episodes": len(result)}
            rollout_seconds = time.perf_counter() - rollout_started
            batch, padding = pad_dataproto_to_divisor(result, workers.world_size)
            if padding:
                batch.batch["response_mask"][-padding:] = 0
            return result, batch, metrics, indices, rollout_seconds, switch_seconds

        if native and not args.resume:
            n_prepare = preparation_batches(config)
            if n_prepare:
                # Cover every active domain while keeping each preparation batch domain-pure.
                n_prepare = max(n_prepare, len(routes))
                preparation_started = time.perf_counter()
                for number in range(1, n_prepare + 1):
                    route = route_for_step(routes, number)
                    result, batch, metrics, indices, elapsed, switch = collect(route, number, preparing=True)
                    prepared = workers.prepare_method_batch(batch)
                    metrics.update(prepared.meta_info.get("scoring_metrics", {}))
                    metrics.update(phase="calibration", calibration_batch=number, domain=route.domain,
                                   sampled_dataset_indices=indices.tolist(), **{"time/rollout": elapsed, "time/teacher_switch": switch})
                    with (output / "calibration_metrics.jsonl").open("a") as stream:
                        stream.write(json.dumps(json_value(metrics), allow_nan=False) + "\n")
                    print(json.dumps(json_value(metrics)), flush=True)
                summary = workers.finish_preparation()
                workers.save_method_state(str(output / "initial_method_state.pt"))
                write_json(output / "calibration.json", {"batches": n_prepare,
                    "seconds": time.perf_counter() - preparation_started, "workers": summary,
                    "identity": identity, "top_k": args.top_k})

        write_json(output / "timing_init.json", {
            "resumed_from_step": start_step,
            "is_initial_segment": (start_step == 0),
            "init_and_calibration_seconds": time.perf_counter() - started,
        })

        for step in range(start_step + 1, args.steps + 1):
            step_started = time.perf_counter()
            route = route_for_step(routes, step)
            domain = route.domain
            result, batch, metrics, indices, rollout_seconds, switch_seconds = collect(route, step)
            scores = workers.score_batch(batch)
            scoring = scores.meta_info.pop("scoring_metrics", {})
            update = workers.update_opd(batch.union(scores))
            final_step = step
            metrics.update(scoring)
            metrics.update(update.meta_info["metrics"])
            metrics.update(step=step, domain=domain, teacher=route.teacher, phase="train",
                           sampled_dataset_indices=indices.tolist(), **{"time/rollout": rollout_seconds,
                                                                        "time/teacher_switch": switch_seconds})
            dump_trajectories(output / f"train_step_{step}.jsonl", result, tokenizer)
            # Driver wall time includes RPC, loading/offloading and trajectory writing.
            # Validation/checkpointing and console/metrics writing are outside this timer.
            metrics["time/step"] = time.perf_counter() - step_started
            with (output / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(json_value(metrics), allow_nan=False) + "\n")
            print(json.dumps(json_value(metrics)), flush=True)
            if should_validate(step, args.steps, getattr(args, "val_every", None)):
                run_validation(workers, tokenizer, validation, step, output, env_cache=validation_env_cache)
            if not args.no_save and (step % args.save_every == 0 or step == args.steps):
                destination = checkpoints / f"global_step_{step}"
                workers.save_checkpoint(str(destination / "actor"), None, step, max_ckpt_to_keep=None)
                if native:
                    workers.save_method_state(str(destination / "method_state.pt"))
                write_json(destination / "runner.json", {"step": step, "identity": identity})
                OmegaConf.save(config, destination / "run_config.yaml")
                _sync_checkpoint_meta_to_gcs(destination)
                prune_checkpoints(checkpoints, args.keep_checkpoints, identity, slim_only=getattr(args, "slim_old_checkpoints", False))
                write_json(output / "checkpoint.json", {"checkpoint": str(destination),
                                                         "hf_model": str(destination / "actor/huggingface")})
    except BaseException as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        cleanup_errors = []
        validation_env_cache.close()
        for pair in env_cache.values():
            for env in pair:
                try:
                    env.close()
                except Exception as error:
                    cleanup_errors.append(str(error))
        if tpu and failure is None and final_step >= args.steps and os.environ.get("MOPD_64CHIP_UNIT"):
            try:
                _wait_tpu64_peers_before_engine_close(root)
            except Exception as error:
                print(f"[mopd_runner] Warning during 64-chip peer completion wait: {error}", flush=True)
        if tpu and workers is not None and hasattr(workers, "close_engine"):
            try:
                workers.close_engine()
            except Exception as error:
                cleanup_errors.append(str(error))
        if ray_owned:
            ray.shutdown()
        if retriever:
            retriever.close()
        write_json(output / "status.json", {"status": "failed" if failure or cleanup_errors else "completed",
            "step": final_step, "seconds": time.perf_counter() - started, "error": failure,
            "cleanup_errors": cleanup_errors})
        if cleanup_errors and not failure:
            raise RuntimeError(f"Environment cleanup failed: {cleanup_errors}")
    return output


def _wait_tpu64_peers_before_engine_close(project_root: Path) -> None:
    """Keep TPU libtpu session alive at Step 300 until active 64-chip peers also finish Step 300."""
    from contextlib import closing
    from opd.training.tpu_worker import _gcs_location

    unit = os.environ.get("MOPD_64CHIP_UNIT", "").strip()
    sess_id = os.environ.get("MOPD_UNIT_SESSION_ID", "").strip()
    if not unit or not sess_id:
        return
    loc = _gcs_location(project_root)
    if loc is None:
        return
    bucket_name, rel_base = loc
    rel_base = rel_base.rstrip("/")
    sync_pfx = f"{rel_base}/checkpoints/_tpu64_sync/unit_{unit}/{sess_id}/phase1_hosts/"
    from google.cloud import storage

    with closing(storage.Client()) as client:
        bucket = client.bucket(bucket_name)
        peers = []
        for bl in client.list_blobs(bucket, prefix=sync_pfx):
            try:
                peers.append(json.loads(bl.download_as_bytes(timeout=15).decode("utf-8")))
            except Exception:
                pass
        targets = [
            (p["run_name"], int(p["steps"]))
            for p in peers
            if p.get("mode") not in ("eval_only", "idle_companion") and p.get("run_name") and p.get("steps")
        ]
        if not targets:
            return
        print(
            f"[mopd_runner] Holding TPU session alive on unit {unit} ({sess_id}) until all "
            f"{len(targets)} active peers reach final checkpoint...",
            flush=True,
        )
        deadline = time.monotonic() + 86400 * 3
        while time.monotonic() < deadline:
            if all(
                bucket.blob(f"{rel_base}/checkpoints/{rn}/global_step_{st}/actor/huggingface/model.safetensors").exists()
                for rn, st in targets
            ):
                print(f"[mopd_runner] All {len(targets)} peers on unit {unit} finished Phase 1; releasing TPU engine.", flush=True)
                return
            time.sleep(15)


def _sync_checkpoint_meta_to_gcs(destination: Path) -> None:
    """Ensure small metadata files written via gcsfuse are immediately visible to strongly consistent GCS listings."""
    from contextlib import closing
    from opd.training.tpu_worker import _gcs_location

    loc = _gcs_location(destination)
    if loc is None:
        return
    bucket_name, rel_prefix = loc
    prefix = rel_prefix.rstrip("/") + "/"
    try:
        from google.cloud import storage

        with closing(storage.Client()) as client:
            bucket = client.bucket(bucket_name)
            for rel in (
                "runner.json",
                "run_config.yaml",
                "actor/huggingface/config.json",
                "actor/huggingface/tokenizer_config.json",
                "actor/huggingface/tokenizer.json",
            ):
                local_f = destination / rel
                if local_f.is_file():
                    bucket.blob(prefix + rel).upload_from_filename(str(local_f), timeout=60)
    except Exception as exc:
        print(f"[checkpoint_meta] WARNING: GCS metadata sync fallback on {destination} ({exc})", flush=True)


def prune_checkpoints(directory, keep, identity, *, slim_only=False):
    """Prune (or slim .pt resume shards from) complete checkpoints of this exact MOPD run identity.

    A checkpoint is counted as complete ONLY when runner.json, run_config.yaml,
    all world_size ranks of (model, optim, extra_state).pt, actor/huggingface,
    and method_state.pt (for native MOPD) are verified non-empty (using strongly
    consistent GCS object listings when directory resides on gcsfuse). Older
    checkpoints are never touched until keep newer complete checkpoints exist.
    """
    if keep is None or keep < 1:
        return
    import re
    import shutil
    from contextlib import closing
    from opd.training.checkpoints import _hf_export_complete, _tree_has_links, _nonempty_regular_file
    from opd.training.tpu_worker import _gcs_location

    root_dir = Path(directory)
    loc = _gcs_location(root_dir)
    gcs_blobs: dict[str, int] | None = None
    gcs_runner_texts: dict[str, str] = {}
    if loc is not None:
        bucket_name, rel_prefix = loc
        base_pfx = rel_prefix.rstrip("/") + "/"
        try:
            from google.cloud import storage

            with closing(storage.Client()) as client:
                bucket = client.bucket(bucket_name)
                gcs_blobs = {}
                for bl in client.list_blobs(bucket, prefix=base_pfx):
                    rel = bl.name[len(base_pfx) :]
                    gcs_blobs[rel] = int(bl.size or 0)
                    if re.fullmatch(r"global_step_\d+/runner\.json", rel) and (bl.size or 0) > 0:
                        gcs_runner_texts[rel] = bl.download_as_bytes(timeout=30).decode("utf-8", "replace")
        except Exception as exc:
            print(f"[prune_checkpoints] WARNING: GCS listing fallback to POSIX on {root_dir} ({exc})", flush=True)
            gcs_blobs = None

    completed = []
    world = identity["world_size"]

    if gcs_blobs is not None:
        step_names = sorted({rel.split("/", 1)[0] for rel in gcs_blobs if re.match(r"^global_step_\d+/", rel)})
        for ckpt_name in step_names:
            checkpoint = root_dir / ckpt_name
            if checkpoint.exists() and _tree_has_links(checkpoint):
                continue
            r_key = f"{ckpt_name}/runner.json"
            c_key = f"{ckpt_name}/run_config.yaml"
            if gcs_blobs.get(r_key, 0) <= 0 or gcs_blobs.get(c_key, 0) <= 0:
                continue
            try:
                state = json.loads(gcs_runner_texts[r_key])
            except (KeyError, ValueError):
                continue
            if not isinstance(state, dict) or not isinstance(state.get("step"), int):
                continue
            if ckpt_name != f"global_step_{state['step']}":
                continue
            saved_identity = state.get("identity")
            if not isinstance(saved_identity, dict) or normalize_method_fields(saved_identity) != normalize_method_fields(identity):
                continue
            if "native_mopd" in identity and gcs_blobs.get(f"{ckpt_name}/method_state.pt", 0) <= 0:
                continue
            hf_ok = (
                gcs_blobs.get(f"{ckpt_name}/actor/huggingface/config.json", 0) > 0
                and gcs_blobs.get(f"{ckpt_name}/actor/huggingface/tokenizer_config.json", 0) > 0
                and gcs_blobs.get(f"{ckpt_name}/actor/huggingface/tokenizer.json", 0) > 0
                and gcs_blobs.get(f"{ckpt_name}/actor/huggingface/model.safetensors", 0) > 0
            )
            if not hf_ok:
                continue
            pts_ok = all(
                gcs_blobs.get(f"{ckpt_name}/actor/{kind}_world_size_{world}_rank_{rank}.pt", 0) > 0
                for rank in range(world)
                for kind in ("model", "optim", "extra_state")
            )
            if not pts_ok:
                continue
            completed.append((state["step"], checkpoint))
    else:
        for checkpoint in root_dir.glob("global_step_*"):
            state_path = checkpoint / "runner.json"
            cfg_path = checkpoint / "run_config.yaml"
            if _tree_has_links(checkpoint) or not _nonempty_regular_file(state_path) or not _nonempty_regular_file(cfg_path):
                continue
            try:
                state = json.loads(state_path.read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(state, dict) or not isinstance(state.get("step"), int):
                continue
            saved_identity = state.get("identity")
            if not isinstance(saved_identity, dict) or normalize_method_fields(saved_identity) != normalize_method_fields(identity):
                continue
            if "native_mopd" in identity and not _nonempty_regular_file(checkpoint / "method_state.pt"):
                continue
            try:
                hf_complete = _hf_export_complete(checkpoint / "actor/huggingface")
            except (OSError, ValueError, AttributeError):
                continue
            if checkpoint.name != f"global_step_{state.get('step')}" or not hf_complete:
                continue
            if not all(_nonempty_regular_file(checkpoint / "actor" / f"{kind}_world_size_{world}_rank_{rank}.pt")
                       for rank in range(world) for kind in ("model", "optim", "extra_state")):
                continue
            completed.append((state["step"], checkpoint))

    for _, checkpoint in sorted(completed)[:-keep]:
        if slim_only:
            _slim_checkpoint_pt_shards(checkpoint)
        else:
            shutil.rmtree(checkpoint)


def _slim_checkpoint_pt_shards(checkpoint: Path) -> None:
    """Delete heavy FP32 master/AdamW .pt shards from an older checkpoint while preserving actor/huggingface."""
    from opd.training.tpu_worker import _gcs_location

    actor_dir = Path(checkpoint) / "actor"
    loc = _gcs_location(actor_dir)
    if loc is not None:
        bucket_name, rel_prefix = loc
        prefix = rel_prefix.rstrip("/") + "/"
        try:
            from contextlib import closing
            from google.cloud import storage

            with closing(storage.Client()) as client:
                bucket = client.bucket(bucket_name)
                if bucket.blob(f"{prefix}huggingface/model.safetensors").exists():
                    for blob in list(client.list_blobs(bucket, prefix=prefix)):
                        name = blob.name[len(prefix) :]
                        if "/" not in name and name.endswith(".pt") and "_world_size_" in name:
                            blob.delete()
        except Exception as exc:
            print(f"[prune_checkpoints] WARNING: GCS slimming fallback on {actor_dir} ({exc})", flush=True)
    if (actor_dir / "huggingface" / "model.safetensors").is_file():
        for pt_file in actor_dir.glob("*_world_size_*_rank_*.pt"):
            pt_file.unlink(missing_ok=True)

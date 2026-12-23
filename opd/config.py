"""Compose benchmark, model, algorithm and runtime settings independently."""

import math
from pathlib import Path

from omegaconf import OmegaConf

from opd.runtime import CODE_ROOT, PROJECT_ROOT, within_workspace
from opd.models import resolve_model
from opd.method_names import normalize_method_fields


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _positive_finite(value, name, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}, got {value!r}")


def validate_runtime_parameters(config):
    """Reject impossible runs after all CLI and OmegaConf overrides resolve."""
    if config.opd_run.command in {"train", "smoke", "matrix"}:
        _positive_integer(config.trainer.total_training_steps, "trainer.total_training_steps")
    for name in ("trainer.n_gpus_per_node", "trainer.save_freq", "trainer.test_freq",
                 "data.max_prompt_length", "data.max_response_length", "env.max_steps",
                 "actor_rollout_ref.opd.top_k", "actor_rollout_ref.opd.token_chunk_size"):
        _positive_integer(OmegaConf.select(config, name), name)
    _positive_finite(config.actor_rollout_ref.actor.optim.lr, "actor_rollout_ref.actor.optim.lr")
    _positive_finite(config.actor_rollout_ref.rollout.gpu_memory_utilization,
                     "actor_rollout_ref.rollout.gpu_memory_utilization", maximum=1)


def build_config(args):
    from opd.benchmarks import build_benchmark_config, canonicalize_benchmark
    from opd.methods import get_method

    root = Path(args.project_root).resolve()
    smoke = args.profile == "smoke"
    benchmark = canonicalize_benchmark(args.benchmark)
    benchmark_config = build_benchmark_config(benchmark, root, profile=args.profile, seed=args.seed,
                                               val_batch_size=args.eval_size)
    base = OmegaConf.load(CODE_ROOT / "verl/trainer/config/ppo_trainer.yaml")
    model_path = resolve_model(args.student)
    teacher_path = resolve_model(args.teacher)
    reference_path = model_path if args.reference is None else resolve_model(args.reference)
    steps = args.steps if args.steps is not None else (1 if smoke else 300)
    method_config = OmegaConf.to_container(OmegaConf.from_dotlist(args.method_option or []))
    method_config.setdefault("clip_epsilon", 0.2)
    method = get_method(args.method, method_config)
    method_config = method.config.as_dict()
    overrides = {
        "data": {"return_raw_chat": True, "apply_chat_template_kwargs": {"enable_thinking": False}, "truncation": "left"},
        "actor_rollout_ref": {
            "model": {"path": str(model_path), "use_remove_padding": False, "use_fused_kernels": False, "enable_gradient_checkpointing": True},
            "actor": {"ppo_mini_batch_size": max(1, args.gpus), "ppo_micro_batch_size_per_gpu": 1,
                      "ppo_epochs": 1, "entropy_coeff": 0.0, "use_invalid_action_penalty": False,
                      "use_kl_loss": False, "use_torch_compile": False,
                      "optim": {"lr": args.lr, "weight_decay": 0.0, "total_training_steps": steps},
                      "fsdp_config": {"param_offload": True, "optimizer_offload": True},
                      "checkpoint": {"contents": ["model", "optimizer", "extra", "hf_model"]}},
            "ref": {"log_prob_micro_batch_size_per_gpu": 1},
            "rollout": {"name": args.rollout_backend, "temperature": 1.0, "top_p": 1.0, "top_k": -1,
                        "tensor_model_parallel_size": 1, "log_prob_micro_batch_size_per_gpu": 1,
                        "gpu_memory_utilization": args.gpu_memory_utilization,
                        "max_num_seqs": 8 if smoke else 64, "max_num_batched_tokens": 8192,
                        "enforce_eager": True, "enable_chunked_prefill": True,
                        "val_kwargs": {"temperature": 0.0 if benchmark == "searchqa" else 0.4,
                                       "do_sample": benchmark != "searchqa", "top_p": 1.0, "top_k": -1},
                        "seed": args.seed, "engine_kwargs": {"vllm": {"gdn_prefill_backend": "triton",
                                                                 "limit_mm_per_prompt": {"image": 0, "video": 0}}}},
            "opd": {"method": method.name, "method_label": method.label, "method_config": method_config, "top_k": args.top_k,
                    "teacher_path": str(teacher_path), "reference_path": str(reference_path),
                    "token_chunk_size": 64, "evaluation_only": args.command == "eval", "plugins": args.plugin},
        },
        "algorithm": {"adv_estimator": "reinforce", "use_kl_in_reward": False, "filter_groups": {"enable": False}},
        "trainer": {"total_training_steps": steps, "n_gpus_per_node": args.gpus, "nnodes": 1,
                    "save_freq": 25, "test_freq": 25, "max_actor_ckpt_to_keep": 1,
                    "resume_mode": "disable", "logger": ["console"]},
        "opd_run": {"benchmark": benchmark, "profile": args.profile, "seed": args.seed,
                    "root": str(root), "run_name": args.run_name, "eval_after": not args.no_eval,
                    "save": not args.no_save, "resume": args.resume, "command": args.command,
                    "eval_limit": args.eval_size},
    }
    config = OmegaConf.merge(base, benchmark_config, overrides, OmegaConf.from_dotlist(args.set or []))
    for key, value in normalize_method_fields({
        "method": config.actor_rollout_ref.opd.method,
        "method_label": config.actor_rollout_ref.opd.method_label,
    }).items():
        config.actor_rollout_ref.opd[key] = value
    if args.response_length is not None:
        config.data.max_response_length = args.response_length
    if args.max_env_steps is not None:
        config.env.max_steps = args.max_env_steps
    elif smoke:
        config.env.max_steps = min(2, config.env.max_steps)
    if config.actor_rollout_ref.actor.ppo_epochs != 1:
        raise ValueError("Aligned worker currently requires one optimizer update per rollout batch")
    if config.actor_rollout_ref.rollout.temperature != 1 or config.actor_rollout_ref.rollout.top_p != 1 or config.actor_rollout_ref.rollout.top_k > 0:
        raise ValueError("Aligned training requires temperature=1 and full-support top_p=1")
    if config.actor_rollout_ref.model.use_remove_padding or config.actor_rollout_ref.actor.ulysses_sequence_parallel_size != 1:
        raise ValueError("Qwen3.5 scorer currently requires padded single-sequence forwards and sequence parallel size 1")
    for path in (root / "results", root / "checkpoints", root / "logs"):
        within_workspace(path, root)
    OmegaConf.resolve(config)
    # Shared overrides must follow the same explicit-path rules as CLI flags.
    config.actor_rollout_ref.model.path = str(resolve_model(config.actor_rollout_ref.model.path))
    config.actor_rollout_ref.opd.teacher_path = str(resolve_model(config.actor_rollout_ref.opd.teacher_path))
    config.actor_rollout_ref.opd.reference_path = str(resolve_model(config.actor_rollout_ref.opd.reference_path))
    validate_runtime_parameters(config)
    # --set applies after the first benchmark fragment. Refresh generated paths
    # to match the final sizes; an explicitly different file remains untouched.
    final_benchmark = build_benchmark_config(
        benchmark, root, profile=config.opd_run.profile, seed=config.opd_run.seed,
        train_batch_size=config.data.train_batch_size,
        val_batch_size=config.data.val_batch_size, rollout_n=config.env.rollout.n,
    )
    for key in ("train_files", "val_files"):
        if config.data[key] == benchmark_config["data"][key]:
            config.data[key] = final_benchmark["data"][key]
    from opd.training.checkpoints import validate_resume
    validate_resume(config)
    return config

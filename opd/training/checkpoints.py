"""Read-only checkpoint identity validation before starting models or workers."""

from copy import deepcopy
import json
import os
from pathlib import Path
import re
import shutil
import stat

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from yaml import YAMLError

from opd.method_names import normalize_method_fields


def _plain(config):
    value = OmegaConf.to_container(config, resolve=True) if OmegaConf.is_config(config) else deepcopy(config)
    if not isinstance(value, dict):
        raise ValueError("Resume configuration must be a mapping")
    return value


def _get(config, key, source):
    value = config
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f"{source} is missing required resume identity field {key}")
        value = value[part]
    return value


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _path(value, root, name):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{name} must be a nonempty local path")
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"{name} must be inside project root {root}: {candidate}")
    return candidate


def _without(values, *keys):
    if not isinstance(values, dict):
        raise ValueError("Checkpoint training configuration sections must be mappings")
    result = deepcopy(values)
    for key in keys:
        result.pop(key, None)
    return result


def _training_identity(config, root, source):
    # Required fields are checked explicitly so two incomplete snapshots cannot
    # accidentally compare equal. Remaining fields in each training section are
    # compared too, including optimizer settings and method plugin parameters.
    required = (
        "actor_rollout_ref.model.path", "actor_rollout_ref.opd.method",
        "actor_rollout_ref.opd.method_config", "actor_rollout_ref.opd.top_k",
        "actor_rollout_ref.opd.teacher_path", "actor_rollout_ref.opd.reference_path",
        "opd_run.benchmark", "opd_run.profile", "opd_run.seed",
        "data.train_files", "data.train_batch_size", "data.max_prompt_length",
        "data.max_response_length", "actor_rollout_ref.rollout.temperature",
        "actor_rollout_ref.rollout.top_p", "actor_rollout_ref.rollout.top_k",
        "actor_rollout_ref.rollout.seed", "env.env_name", "env.seed",
        "env.max_steps", "env.history_length", "env.rollout.n",
    )
    for key in required:
        _get(config, key, source)
    actor_ref = _get(config, "actor_rollout_ref", source)
    model = deepcopy(actor_ref["model"])
    model["path"] = str(_path(model["path"], root, f"{source} student path"))
    opd = normalize_method_fields(_without(actor_ref["opd"], "evaluation_only"))
    for name in ("teacher_path", "reference_path"):
        opd[name] = str(_path(opd[name], root, f"{source} {name}"))
    actor = _without(_get(config, "actor_rollout_ref.actor", source), "checkpoint")
    if "optim" in actor:
        actor["optim"] = _without(actor["optim"], "total_training_steps")
    data = _without(config["data"], "val_files", "val_batch_size")
    train_files = data["train_files"]
    if isinstance(train_files, str):
        train_files = [train_files]
    if not isinstance(train_files, (list, tuple)) or not train_files:
        raise ValueError(f"{source} data.train_files must name at least one local data file")
    data["train_files"] = [str(_path(p, root, f"{source} data.train_files")) for p in train_files]
    env = {key: deepcopy(config["env"][key]) for key in ("env_name", "seed", "max_steps", "history_length", "rollout")}
    benchmark = config["opd_run"]["benchmark"]
    env_key = "search" if benchmark == "searchqa" else benchmark
    if env_key in config["env"]:
        env[env_key] = _without(config["env"][env_key], "eval_dataset", "fixed_eval_tasks", "fixed_eval_seed")
        if "data_root" in env[env_key]:
            env[env_key]["data_root"] = str(_path(env[env_key]["data_root"], root, f"{source} env.{env_key}.data_root"))
    trainer = config.get("trainer", {})
    return {
        "actor_rollout_ref": {
            "model": model, "opd": opd, "actor": actor,
            "ref": deepcopy(actor_ref.get("ref", {})),
            "rollout": _without(actor_ref["rollout"], "val_kwargs"),
        },
        "data": data, "env": env, "algorithm": deepcopy(config.get("algorithm", {})),
        "trainer": {key: trainer.get(key) for key in ("n_gpus_per_node", "nnodes")},
        "opd_run": {key: config["opd_run"][key] for key in ("benchmark", "profile", "seed")},
    }


def _differences(saved, current, prefix=""):
    if isinstance(saved, dict) and isinstance(current, dict):
        result = []
        for key in sorted(set(saved) | set(current)):
            name = f"{prefix}.{key}" if prefix else key
            if key not in saved or key not in current:
                result.append(f"{name}: field is missing from {'checkpoint' if key not in saved else 'current config'}")
            else:
                result.extend(_differences(saved[key], current[key], name))
        return result
    if saved != current:
        return [f"{prefix}: checkpoint={saved!r}, requested={current!r}"]
    return []


def validate_resume(config):
    """Validate resume identity; return {step, cursor, seed}, or None without resume.

    Train/smoke preserve the training identity while allowing total-step
    extension and changes to run name, evaluation, logging and checkpoint-save
    settings. Eval checks student path and benchmark only; its evaluation seed
    may differ, but the checkpoint's original seed/cursor must be self-consistent.
    This validates metadata and paths, not model/data file contents or bitwise
    reproducibility of environment/vLLM random state. It never writes metadata.
    """
    current = _plain(config)
    resume_value = current.get("opd_run", {}).get("resume")
    if resume_value is None:
        return None
    root = Path(_get(current, "opd_run.root", "Current config")).expanduser().resolve()
    resume = _path(resume_value, root, "Resume checkpoint")
    if not resume.is_dir():
        raise ValueError(f"Resume checkpoint directory does not exist: {resume}")
    paths = {name: _path(resume / name, root, name) for name in ("run_config.yaml", "runner.json", "actor")}
    if not paths["run_config.yaml"].is_file():
        raise ValueError(f"Cannot validate resume identity: missing {resume / 'run_config.yaml'}. Legacy checkpoints require provenance-verified metadata; defaults cannot reconstruct the original run.")
    if not paths["runner.json"].is_file() or not paths["actor"].is_dir():
        raise ValueError(f"Incomplete checkpoint {resume}: runner.json and actor/ are required")
    try:
        saved = _plain(OmegaConf.load(paths["run_config.yaml"]))
        state = json.loads(paths["runner.json"].read_text())
    except Exception as exc:
        raise ValueError(f"Cannot read checkpoint metadata in {resume}: {exc}") from exc
    if not isinstance(state, dict):
        raise ValueError("runner.json must contain an object with step, cursor and seed")
    saved_root = Path(_get(saved, "opd_run.root", "Checkpoint config")).expanduser().resolve()
    if saved_root != root:
        raise ValueError(f"Checkpoint project root mismatch: checkpoint={saved_root}, requested={root}")
    for key in ("step", "cursor", "seed"):
        if key not in state:
            raise ValueError(f"runner.json is missing required field {key}")
        _integer(state[key], f"runner.json {key}")
    stored_seed = _integer(_get(saved, "opd_run.seed", "Checkpoint config"), "Checkpoint config seed")
    if state["seed"] != stored_seed:
        raise ValueError(f"Checkpoint seed mismatch: runner.json={state['seed']}, run_config.yaml={stored_seed}")
    batch_size = _integer(_get(saved, "data.train_batch_size", "Checkpoint config"), "Checkpoint train_batch_size", 1)
    if state["cursor"] != state["step"] * batch_size:
        raise ValueError(f"Checkpoint cursor mismatch: cursor={state['cursor']}, expected step*train_batch_size={state['step'] * batch_size}")
    named_step = re.fullmatch(r"global_step_(\d+)", resume.name)
    if named_step and int(named_step.group(1)) != state["step"]:
        raise ValueError(f"Checkpoint step mismatch: directory {resume.name}, runner.json step={state['step']}")
    stored_total = _integer(_get(saved, "trainer.total_training_steps", "Checkpoint config"), "Checkpoint total_training_steps", 1)
    if state["step"] > stored_total:
        raise ValueError(f"Checkpoint step {state['step']} exceeds saved total_training_steps {stored_total}")
    command = _get(current, "opd_run.command", "Current config")
    if command == "eval":
        identities = []
        for values, source in ((saved, "Checkpoint config"), (current, "Current config")):
            identities.append({
                "actor_rollout_ref.model.path": str(_path(_get(values, "actor_rollout_ref.model.path", source), root, f"{source} student path")),
                "opd_run.benchmark": _get(values, "opd_run.benchmark", source),
            })
    else:
        identities = [_training_identity(values, root, source) for values, source in ((saved, "Checkpoint config"), (current, "Current config"))]
        requested_total = _integer(_get(current, "trainer.total_training_steps", "Current config"), "Requested total_training_steps", 1)
        if requested_total <= state["step"]:
            raise ValueError(f"Resume would perform zero updates: requested total_training_steps={requested_total} must exceed checkpoint step={state['step']}")
        if requested_total < stored_total:
            raise ValueError(f"Resume may extend total_training_steps, not reduce it: checkpoint={stored_total}, requested={requested_total}")
    differences = _differences(*identities)
    if differences:
        raise ValueError("Resume identity mismatch; restore the original training settings explicitly:\n" + "\n".join(f"- {item}" for item in differences))
    return {key: state[key] for key in ("step", "cursor", "seed")}


def _nonempty_regular_file(path):
    try:
        metadata = path.lstat()
        return stat.S_ISREG(metadata.st_mode) and metadata.st_size > 0
    except OSError:
        return False


def _tree_has_links(path):
    if path.is_symlink():
        return True
    for base, directories, files in os.walk(path, followlinks=False):
        if any((Path(base) / name).is_symlink() for name in directories + files):
            return True
    return False


def _hf_export_complete(directory):
    # Structural validation only: never deserialize multi-GB tensor files merely
    # to choose retention. These are the tokenizer assets emitted for Qwen3.5.
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        if not _nonempty_regular_file(directory / name):
            return False
    if not isinstance(json.loads((directory / "config.json").read_text()), dict):
        return False
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index = directory / index_name
        if index.exists():
            if not _nonempty_regular_file(index):
                return False
            weight_map = json.loads(index.read_text()).get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                return False
            for shard in set(weight_map.values()):
                if not isinstance(shard, str) or Path(shard).name != shard:
                    return False
                if not _nonempty_regular_file(directory / shard):
                    return False
            return True
    return any(_nonempty_regular_file(directory / name) for name in ("model.safetensors", "pytorch_model.bin"))


def _completed_checkpoint(path, run_root, project_root):
    """Return a retention record, or None for anything unsafe/incomplete."""
    try:
        match = re.fullmatch(r"global_step_(\d+)", path.name)
        if not match or not path.is_dir() or _tree_has_links(path):
            return None
        for name in ("runner.json", "run_config.yaml"):
            if not _nonempty_regular_file(path / name):
                return None
        saved = _plain(OmegaConf.load(path / "run_config.yaml"))
        local_dir = _path(_get(saved, "trainer.default_local_dir", "Checkpoint config"), project_root, "Checkpoint run directory")
        if local_dir != run_root:
            return None
        original_resume = saved.get("opd_run", {}).get("resume")
        protected_source = _path(original_resume, project_root, "Original resume source") if original_resume else None
        validation_config = deepcopy(saved)
        validation_config["opd_run"].update(resume=str(path), command="eval")
        state = validate_resume(validation_config)
        world_size = (
            _integer(_get(saved, "trainer.n_gpus_per_node", "Checkpoint config"), "Checkpoint GPUs", 1)
            * _integer(_get(saved, "trainer.nnodes", "Checkpoint config"), "Checkpoint nodes", 1)
        )
        for rank in range(world_size):
            for kind in ("model", "optim", "extra_state"):
                if not _nonempty_regular_file(path / "actor" / f"{kind}_world_size_{world_size}_rank_{rank}.pt"):
                    return None
        if not _hf_export_complete(path / "actor/huggingface"):
            return None
        metadata = path.stat()
        return {
            "path": path, "step": state["step"], "protected_source": protected_source,
            "identity": (metadata.st_dev, metadata.st_ino, metadata.st_mtime_ns),
        }
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OmegaConfBaseException, YAMLError):
        return None


def prune_completed_checkpoints(checkpoint_root, keep):
    """Remove older complete checkpoints belonging to this single run.

    Call only after all distributed actor/HF files, runner.json and
    run_config.yaml were successfully saved. None disables retention; otherwise
    keep must be positive. Incomplete directories and trees containing symlinks
    are never removed or counted toward the limit. Resume sources referenced by
    the run's metadata are protected, so retention may exceed keep. Return the
    deleted directory names as strings. No other run is scanned or removed.
    """
    if keep is None:
        return []
    _integer(keep, "Checkpoint keep", 1)
    supplied = Path(checkpoint_root).expanduser().absolute()
    # The runner owns PROJECT/checkpoints/RUN. Do not accept an alias to another
    # run, a checkpoint directory itself, or the shared checkpoints parent.
    if any(path.is_symlink() for path in (supplied, *supplied.parents)):
        raise ValueError(f"Checkpoint rotation root must not contain symlinks: {supplied}")
    run_root = supplied.resolve()
    if run_root.parent.name != "checkpoints" or not run_root.is_dir():
        raise ValueError(f"Checkpoint rotation requires an existing PROJECT/checkpoints/RUN directory: {run_root}")
    project_root = run_root.parent.parent
    candidates = []
    protected = set()
    for path in run_root.iterdir():
        if not re.fullmatch(r"global_step_(\d+)", path.name) or path.is_symlink():
            continue
        # Even an incomplete save can record a resume source; preserve it. Do
        # not follow metadata symlinks while collecting this protection set.
        metadata = path / "run_config.yaml"
        if _nonempty_regular_file(metadata):
            try:
                saved = _plain(OmegaConf.load(metadata))
                source = saved.get("opd_run", {}).get("resume")
                if source:
                    protected.add(_path(source, project_root, "Original resume source"))
            except (OSError, ValueError, TypeError, AttributeError, OmegaConfBaseException, YAMLError):
                pass
        record = _completed_checkpoint(path, run_root, project_root)
        if record is not None:
            candidates.append(record)
    candidates.sort(key=lambda item: (item["step"], item["path"].name))
    deleted = []
    for record in candidates[:-keep]:
        path = record["path"]
        if path in protected:
            continue
        # Recheck immediately before deletion; a changed/partial directory must
        # not be removed based on an earlier scan of its metadata.
        current = _completed_checkpoint(path, run_root, project_root)
        if current is None or current["identity"] != record["identity"]:
            continue
        shutil.rmtree(path)
        deleted.append(str(path))
    return deleted

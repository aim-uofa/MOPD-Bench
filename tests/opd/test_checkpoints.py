"""Resume validation tests with tiny metadata fixtures; no model/GPU loading."""

from copy import deepcopy
import json

from omegaconf import OmegaConf
import pytest

from opd.training.checkpoints import prune_completed_checkpoints, validate_resume
from opd.method_names import LEGACY_METHOD_NAMES


def checkpoint(tmp_path, step=4, total=10):
    root = tmp_path / "project"
    destination = root / "checkpoints/original" / f"global_step_{step}"
    (destination / "actor").mkdir(parents=True)
    cfg = {
        "opd_run": {"root": str(root), "resume": None, "command": "train",
                    "benchmark": "webshop", "profile": "standard", "seed": 17,
                    "run_name": "original", "save": True, "eval_after": True, "eval_limit": 32},
        "actor_rollout_ref": {
            "model": {"path": str(root / "models/student"), "override_config": {}},
            "opd": {"method": "exopd", "method_config": {"lambda": 1.5, "clip_epsilon": 0.2},
                    "top_k": 32, "teacher_path": str(root / "models/teacher"),
                    "reference_path": str(root / "models/reference"), "plugins": [],
                    "evaluation_only": False},
            "actor": {"ppo_epochs": 1, "optim": {"lr": 1e-6, "total_training_steps": total},
                      "checkpoint": {"contents": ["model", "optimizer", "extra"]}},
            "ref": {"fsdp_config": {"model_dtype": "float32"}},
            "rollout": {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "seed": 17,
                        "do_sample": True, "n": 1, "val_kwargs": {"temperature": 0.4}},
        },
        "data": {"train_files": str(root / "data/train.parquet"), "train_batch_size": 8,
                 "val_files": str(root / "data/test.parquet"), "val_batch_size": 32,
                 "max_prompt_length": 4096, "max_response_length": 512,
                 "apply_chat_template_kwargs": {"enable_thinking": False}},
        "env": {"env_name": "Webshop", "seed": 17, "max_steps": 15, "history_length": 2,
                "rollout": {"n": 4}, "resources_per_worker": {"num_cpus": 0.1},
                "webshop": {"data_root": str(root / "data/webshop"), "catalog_seed": 0,
                            "fixed_eval_tasks": True, "fixed_eval_seed": 1017}},
        "trainer": {"total_training_steps": total, "n_gpus_per_node": 1, "nnodes": 1,
                    "save_freq": 25, "test_freq": 25, "max_actor_ckpt_to_keep": 1},
        "algorithm": {"use_kl_in_reward": False},
    }
    OmegaConf.save(OmegaConf.create(cfg), destination / "run_config.yaml")
    (destination / "runner.json").write_text(json.dumps({"step": step, "cursor": step * 8, "seed": 17}))
    current = deepcopy(cfg)
    current["opd_run"]["resume"] = str(destination)
    current["trainer"]["total_training_steps"] = total + 5
    current["actor_rollout_ref"]["actor"]["optim"]["total_training_steps"] = total + 5
    return OmegaConf.create(current), destination


def test_no_resume_has_no_metadata_dependency():
    assert validate_resume({"opd_run": {"resume": None}}) is None


def test_valid_resume_returns_original_state_without_changing_config(tmp_path):
    cfg, destination = checkpoint(tmp_path)
    before = OmegaConf.to_yaml(cfg)
    original_files = {p: p.read_bytes() for p in destination.iterdir() if p.is_file()}
    assert validate_resume(cfg) == {"step": 4, "cursor": 32, "seed": 17}
    assert OmegaConf.to_yaml(cfg) == before
    assert all(p.read_bytes() == content for p, content in original_files.items())


@pytest.mark.parametrize("old,new", LEGACY_METHOD_NAMES.items())
def test_resume_accepts_baseline_rename_without_rewriting_metadata(tmp_path, old, new):
    cfg, destination = checkpoint(tmp_path)
    path = destination / "run_config.yaml"
    saved = OmegaConf.load(path)
    saved.actor_rollout_ref.opd.method = old
    saved.actor_rollout_ref.opd.method_label = old
    saved.actor_rollout_ref.opd.method_config = {"clip_epsilon": 0.2}
    OmegaConf.save(saved, path)
    cfg.actor_rollout_ref.opd.method = new
    cfg.actor_rollout_ref.opd.method_label = new
    cfg.actor_rollout_ref.opd.method_config = {"clip_epsilon": 0.2}
    original = path.read_bytes()
    assert validate_resume(cfg)["step"] == 4
    assert path.read_bytes() == original
    cfg.actor_rollout_ref.opd.method_config.clip_epsilon = 0.1
    with pytest.raises(ValueError, match="method_config.clip_epsilon"):
        validate_resume(cfg)


@pytest.mark.parametrize("field,value", [
    ("actor_rollout_ref.opd.method", "vanilla_opd_sampled_token"),
    ("actor_rollout_ref.opd.method_config.lambda", 2.0),
    ("actor_rollout_ref.opd.method_config.clip_epsilon", None),
    ("actor_rollout_ref.opd.top_k", 64),
    ("actor_rollout_ref.opd.plugins", ["different.plugin"]),
    ("opd_run.seed", 42), ("opd_run.benchmark", "alfworld"), ("opd_run.profile", "smoke"),
    ("data.train_batch_size", 16), ("env.rollout.n", 8),
    ("data.max_prompt_length", 2048), ("data.max_response_length", 256),
    ("data.apply_chat_template_kwargs.enable_thinking", True),
    ("actor_rollout_ref.rollout.temperature", 0.9),
    ("actor_rollout_ref.rollout.top_p", 0.9), ("actor_rollout_ref.rollout.top_k", 50),
    ("actor_rollout_ref.rollout.do_sample", False), ("actor_rollout_ref.rollout.seed", 42),
    ("actor_rollout_ref.rollout.n", 2),
    ("env.max_steps", 20), ("env.history_length", 4), ("env.seed", 42),
    ("env.webshop.catalog_seed", 1), ("actor_rollout_ref.actor.optim.lr", 5e-6),
    ("actor_rollout_ref.ref.fsdp_config.model_dtype", "bfloat16"),
    ("trainer.n_gpus_per_node", 2),
])
def test_training_identity_rejects_silent_changes(tmp_path, field, value):
    cfg, _ = checkpoint(tmp_path)
    OmegaConf.update(cfg, field, value)
    with pytest.raises(ValueError, match="Resume identity mismatch") as error:
        validate_resume(cfg)
    assert field in str(error.value)


@pytest.mark.parametrize("field", ["actor_rollout_ref.model.path", "actor_rollout_ref.opd.teacher_path",
                                   "actor_rollout_ref.opd.reference_path", "data.train_files"])
def test_training_identity_compares_canonical_local_paths(tmp_path, field):
    cfg, _ = checkpoint(tmp_path)
    OmegaConf.update(cfg, field, str(tmp_path / "project/replaced-asset"))
    with pytest.raises(ValueError, match="Resume identity mismatch"):
        validate_resume(cfg)


def test_identical_paths_accept_dot_components_and_singleton_file_list(tmp_path):
    cfg, _ = checkpoint(tmp_path)
    cfg.actor_rollout_ref.model.path = str(tmp_path / "project/models/unused/../student")
    cfg.data.train_files = [cfg.data.train_files]
    assert validate_resume(cfg)["step"] == 4


def test_allowed_run_eval_and_save_changes(tmp_path):
    cfg, _ = checkpoint(tmp_path)
    cfg.opd_run.run_name = "continued"
    cfg.opd_run.command = "smoke"
    cfg.opd_run.save = False
    cfg.opd_run.eval_after = False
    cfg.opd_run.eval_limit = 128
    cfg.data.val_files = str(tmp_path / "project/data/other-test.parquet")
    cfg.data.val_batch_size = 128
    cfg.trainer.save_freq = 1
    cfg.trainer.test_freq = 1
    cfg.trainer.max_actor_ckpt_to_keep = 3
    cfg.actor_rollout_ref.rollout.val_kwargs.temperature = 0.0
    cfg.actor_rollout_ref.actor.checkpoint.contents = ["model"]
    assert validate_resume(cfg)["seed"] == 17


def test_eval_only_requires_student_benchmark_and_valid_original_state(tmp_path):
    cfg, _ = checkpoint(tmp_path)
    cfg.opd_run.command = "eval"
    cfg.opd_run.seed = 99
    cfg.opd_run.profile = "smoke"
    cfg.actor_rollout_ref.opd = {"method": "unused", "teacher_path": "/unused/external/teacher"}
    cfg.data.train_files = "/unused/external/train.parquet"
    cfg.data.train_batch_size = 1
    cfg.trainer.total_training_steps = 1
    assert validate_resume(cfg) == {"step": 4, "cursor": 32, "seed": 17}
    cfg.opd_run.benchmark = "searchqa"
    with pytest.raises(ValueError, match="benchmark"):
        validate_resume(cfg)


def test_eval_rejects_wrong_student_model(tmp_path):
    cfg, _ = checkpoint(tmp_path)
    cfg.opd_run.command = "eval"
    cfg.actor_rollout_ref.model.path = str(tmp_path / "project/models/other")
    with pytest.raises(ValueError, match="model.path"):
        validate_resume(cfg)


@pytest.mark.parametrize("total", [1, 4])
def test_resume_must_perform_at_least_one_update(tmp_path, total):
    cfg, _ = checkpoint(tmp_path)
    cfg.trainer.total_training_steps = total
    with pytest.raises(ValueError, match="zero updates"):
        validate_resume(cfg)


def test_resume_does_not_shorten_original_total(tmp_path):
    cfg, _ = checkpoint(tmp_path)
    cfg.trainer.total_training_steps = 6
    with pytest.raises(ValueError, match="not reduce"):
        validate_resume(cfg)


@pytest.mark.parametrize("filename", ["run_config.yaml", "runner.json"])
def test_missing_metadata_is_rejected(tmp_path, filename):
    cfg, destination = checkpoint(tmp_path)
    (destination / filename).unlink()
    with pytest.raises(ValueError, match=filename.replace(".", r"\.")):
        validate_resume(cfg)


def test_missing_actor_directory_is_rejected(tmp_path):
    cfg, destination = checkpoint(tmp_path)
    (destination / "actor").rmdir()
    with pytest.raises(ValueError, match="Incomplete checkpoint"):
        validate_resume(cfg)


@pytest.mark.parametrize("field,value,match", [
    ("seed", 42, "seed mismatch"), ("cursor", 31, "cursor mismatch"),
    ("step", -1, "integer"), ("cursor", True, "integer"), ("seed", "17", "integer"),
    ("step", 4.0, "integer"),
])
def test_bad_runner_state_rejected_even_for_eval(tmp_path, field, value, match):
    cfg, destination = checkpoint(tmp_path)
    cfg.opd_run.command = "eval"
    state = json.loads((destination / "runner.json").read_text())
    state[field] = value
    (destination / "runner.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match=match):
        validate_resume(cfg)


def test_directory_step_and_runner_step_must_agree(tmp_path):
    cfg, destination = checkpoint(tmp_path)
    (destination / "runner.json").write_text(json.dumps({"step": 3, "cursor": 24, "seed": 17}))
    with pytest.raises(ValueError, match="step mismatch"):
        validate_resume(cfg)


def test_missing_identity_cannot_match_another_missing_value(tmp_path):
    cfg, destination = checkpoint(tmp_path)
    saved = OmegaConf.load(destination / "run_config.yaml")
    del saved.actor_rollout_ref.opd.reference_path
    OmegaConf.save(saved, destination / "run_config.yaml")
    del cfg.actor_rollout_ref.opd.reference_path
    with pytest.raises(ValueError, match="missing required resume identity field"):
        validate_resume(cfg)


@pytest.mark.parametrize("entry", ["run_config.yaml", "runner.json", "actor"])
def test_checkpoint_entry_symlink_cannot_escape_root(tmp_path, entry):
    cfg, destination = checkpoint(tmp_path)
    original = destination / entry
    outside = tmp_path / entry
    original.rename(outside)
    original.symlink_to(outside, target_is_directory=entry == "actor")
    with pytest.raises(ValueError, match="inside project root"):
        validate_resume(cfg)


def test_resume_directory_outside_project_is_rejected(tmp_path):
    cfg, _ = checkpoint(tmp_path)
    cfg.opd_run.resume = str(tmp_path / "outside")
    with pytest.raises(ValueError, match="inside project root"):
        validate_resume(cfg)


def test_training_asset_path_outside_root_is_rejected(tmp_path):
    cfg, _ = checkpoint(tmp_path)
    cfg.actor_rollout_ref.opd.teacher_path = str(tmp_path / "external-teacher")
    with pytest.raises(ValueError, match="inside project root"):
        validate_resume(cfg)


def test_empty_resume_is_not_silently_treated_as_a_fresh_run(tmp_path):
    cfg, _ = checkpoint(tmp_path)
    cfg.opd_run.resume = ""
    with pytest.raises(ValueError, match="nonempty local path"):
        validate_resume(cfg)


def test_saved_root_must_match_current_project_even_for_eval(tmp_path):
    cfg, destination = checkpoint(tmp_path)
    cfg.opd_run.command = "eval"
    saved = OmegaConf.load(destination / "run_config.yaml")
    saved.opd_run.root = str(tmp_path / "other-project")
    OmegaConf.save(saved, destination / "run_config.yaml")
    with pytest.raises(ValueError, match="project root mismatch"):
        validate_resume(cfg)


def complete_checkpoint(tmp_path, step, world_size=1, sharded_hf=False):
    _, destination = checkpoint(tmp_path, step=step, total=100)
    saved = OmegaConf.load(destination / "run_config.yaml")
    saved.trainer.default_local_dir = str(destination.parent)
    saved.trainer.n_gpus_per_node = world_size
    OmegaConf.save(saved, destination / "run_config.yaml")
    actor = destination / "actor"
    for rank in range(world_size):
        for kind in ("model", "optim", "extra_state"):
            (actor / f"{kind}_world_size_{world_size}_rank_{rank}.pt").write_bytes(b"test-shard")
    hf = actor / "huggingface"
    hf.mkdir()
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        (hf / name).write_text("{}")
    if sharded_hf:
        mapping = {"layer1": "model-00001-of-00002.safetensors", "layer2": "model-00002-of-00002.safetensors"}
        (hf / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
        for name in mapping.values():
            (hf / name).write_bytes(b"test-weights")
    else:
        (hf / "model.safetensors").write_bytes(b"test-weights")
    return destination


def test_prune_keeps_latest_numeric_steps_and_returns_deleted_directories(tmp_path):
    paths = [complete_checkpoint(tmp_path, step) for step in (1, 2, 10, 11)]
    assert prune_completed_checkpoints(paths[0].parent, 2) == [str(p) for p in paths[:2]]
    assert all(not p.exists() for p in paths[:2])
    assert all(p.exists() for p in paths[2:])


def test_failed_new_save_preserves_last_complete_checkpoint(tmp_path):
    first = complete_checkpoint(tmp_path, 1)
    _, failed = checkpoint(tmp_path, step=2)
    assert prune_completed_checkpoints(first.parent, 1) == []
    assert first.exists() and failed.exists()


@pytest.mark.parametrize("missing", [
    "runner.json", "run_config.yaml", "actor/model_world_size_1_rank_0.pt",
    "actor/optim_world_size_1_rank_0.pt", "actor/extra_state_world_size_1_rank_0.pt",
    "actor/huggingface/config.json", "actor/huggingface/tokenizer.json",
    "actor/huggingface/model.safetensors",
])
def test_prune_does_not_count_or_remove_incomplete_directories(tmp_path, missing):
    first = complete_checkpoint(tmp_path, 1)
    incomplete = complete_checkpoint(tmp_path, 2)
    last = complete_checkpoint(tmp_path, 3)
    (incomplete / missing).unlink()
    assert prune_completed_checkpoints(first.parent, 1) == [str(first)]
    assert incomplete.exists() and last.exists()


def test_prune_validates_every_fsdp_rank(tmp_path):
    first = complete_checkpoint(tmp_path, 1, world_size=2)
    incomplete = complete_checkpoint(tmp_path, 2, world_size=2)
    (incomplete / "actor/optim_world_size_2_rank_1.pt").unlink()
    assert prune_completed_checkpoints(first.parent, 1) == []
    assert first.exists()


def test_prune_validates_all_hf_index_shards(tmp_path):
    first = complete_checkpoint(tmp_path, 1, sharded_hf=True)
    incomplete = complete_checkpoint(tmp_path, 2, sharded_hf=True)
    (incomplete / "actor/huggingface/model-00002-of-00002.safetensors").unlink()
    assert prune_completed_checkpoints(first.parent, 1) == []
    assert first.exists()


def test_prune_empty_shard_is_incomplete(tmp_path):
    first = complete_checkpoint(tmp_path, 1)
    second = complete_checkpoint(tmp_path, 2)
    (second / "actor/huggingface/model.safetensors").write_bytes(b"")
    assert prune_completed_checkpoints(first.parent, 1) == []


def test_prune_preserves_resume_source_even_above_keep_limit(tmp_path):
    source = complete_checkpoint(tmp_path, 1)
    middle = complete_checkpoint(tmp_path, 2)
    newest = complete_checkpoint(tmp_path, 3)
    saved = OmegaConf.load(newest / "run_config.yaml")
    saved.opd_run.resume = str(source)
    OmegaConf.save(saved, newest / "run_config.yaml")
    assert prune_completed_checkpoints(source.parent, 1) == [str(middle)]
    assert source.exists() and newest.exists()


def test_prune_never_scans_other_runs_or_unrelated_entries(tmp_path):
    first = complete_checkpoint(tmp_path, 1)
    newest = complete_checkpoint(tmp_path, 2)
    other = first.parent.parent / "another-run/global_step_1"
    other.mkdir(parents=True)
    marker = other / "keep-me"
    marker.write_text("other run")
    unrelated = first.parent / "notes"
    unrelated.mkdir()
    assert prune_completed_checkpoints(first.parent, 1) == [str(first)]
    assert marker.read_text() == "other run"
    assert unrelated.exists() and newest.exists()


def test_prune_preserves_checkpoint_whose_metadata_belongs_to_another_run(tmp_path):
    copied = complete_checkpoint(tmp_path, 1)
    complete_checkpoint(tmp_path, 2)
    saved = OmegaConf.load(copied / "run_config.yaml")
    saved.trainer.default_local_dir = str(copied.parent.parent / "another-run")
    OmegaConf.save(saved, copied / "run_config.yaml")
    assert prune_completed_checkpoints(copied.parent, 1) == []
    assert copied.exists()


def test_prune_never_follows_checkpoint_directory_symlink(tmp_path):
    first = complete_checkpoint(tmp_path, 1)
    other = tmp_path / "other-run"
    other.mkdir()
    link = first.parent / "global_step_2"
    link.symlink_to(other, target_is_directory=True)
    assert prune_completed_checkpoints(first.parent, 1) == []
    assert first.exists() and link.is_symlink() and other.exists()


def test_prune_leaves_entire_checkpoint_with_internal_symlink_untouched(tmp_path):
    first = complete_checkpoint(tmp_path, 1)
    newest = complete_checkpoint(tmp_path, 2)
    outside = tmp_path / "unrelated-file"
    outside.write_text("preserve")
    (first / "foreign-link").symlink_to(outside)
    assert prune_completed_checkpoints(first.parent, 1) == []
    assert first.exists() and newest.exists() and outside.read_text() == "preserve"


def test_prune_rejects_symlink_root_and_shared_parent(tmp_path):
    first = complete_checkpoint(tmp_path, 1)
    alias = tmp_path / "alias"
    alias.symlink_to(first.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        prune_completed_checkpoints(alias, 1)
    with pytest.raises(ValueError, match="PROJECT/checkpoints/RUN"):
        prune_completed_checkpoints(first.parent.parent, 1)


@pytest.mark.parametrize("keep", [0, -1, True, 1.5])
def test_prune_invalid_keep_rejected_before_deletion(tmp_path, keep):
    first = complete_checkpoint(tmp_path, 1)
    with pytest.raises(ValueError, match="Checkpoint keep"):
        prune_completed_checkpoints(first.parent, keep)
    assert first.exists()


def test_prune_none_disables_rotation(tmp_path):
    first = complete_checkpoint(tmp_path, 1)
    newest = complete_checkpoint(tmp_path, 2)
    assert prune_completed_checkpoints(first.parent, None) == []
    assert first.exists() and newest.exists()


@pytest.mark.parametrize("name,content", [
    ("run_config.yaml", "opd_run: [unfinished"),
    ("runner.json", '{"step":'),
    ("actor/huggingface/config.json", "[invalid-json"),
])
def test_prune_skips_partially_written_metadata(tmp_path, name, content):
    first = complete_checkpoint(tmp_path, 1)
    incomplete = complete_checkpoint(tmp_path, 2)
    (incomplete / name).write_text(content)
    assert prune_completed_checkpoints(first.parent, 1) == []
    assert first.exists() and incomplete.exists()


def test_prune_rejects_hf_index_escape_without_reading_external_shards(tmp_path):
    first = complete_checkpoint(tmp_path, 1)
    incomplete = complete_checkpoint(tmp_path, 2, sharded_hf=True)
    (incomplete / "actor/huggingface/model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layer": "../../../../outside.safetensors"}}))
    assert prune_completed_checkpoints(first.parent, 1) == []
    assert first.exists() and incomplete.exists()

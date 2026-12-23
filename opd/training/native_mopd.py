"""Configuration boundary for native MOPD methods (legacy OPD stays unchanged)."""

from pathlib import Path

from opd.models import resolve_model

NATIVE_METHODS = frozenset({"latent_mopd", "mopd_router", "trust_mopd"})
POOL_METHODS = frozenset({"mopd_router", "trust_mopd"})


def configure_native(config, args, routes):
    name = config.actor_rollout_ref.opd.method
    if name not in NATIVE_METHODS:
        return
    reference = getattr(args, "reference", None)
    if name in POOL_METHODS and not reference:
        raise ValueError(f"{name} requires --reference /absolute/path/to/teachers-pre-RL-base")
    pool = list(dict.fromkeys(str(Path(r.teacher).resolve()) for r in routes))
    if name in POOL_METHODS and len(pool) < 2:
        raise ValueError(f"{name} requires at least two distinct teacher checkpoints")
    if name == "trust_mopd" and args.top_k < 2:
        raise ValueError("TrustMOPD centered displacement requires --top-k >= 2")
    config.actor_rollout_ref.opd.native_mopd = {
        "version": 1, "teacher_pool": pool,
        "reference": str(resolve_model(reference)) if reference is not None else None,
    }


def worker_class(method):
    if method in NATIVE_METHODS:
        from opd.training.native_worker import NativeMOPDWorker
        return NativeMOPDWorker
    from opd.training.worker import OPDWorker
    return OPDWorker


def preparation_batches(config):
    name = config.actor_rollout_ref.opd.method
    options = config.actor_rollout_ref.opd.method_config
    if name == "trust_mopd":
        return int(options.calibration_batches)
    if name == "latent_mopd" and options.regime == "cross_family":
        return int(options.ridge_batches)
    return 0

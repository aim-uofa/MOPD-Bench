"""Device selection for standalone vLLM evaluation."""

from importlib.util import find_spec
import os


def is_tpu():
    if find_spec("tpu_inference") is not None:
        from vllm.platforms import current_platform
        if current_platform.is_tpu():
            return True
    if os.environ.get("OPD_REQUIRE_TPU") == "1":
        raise ValueError("TPU evaluation requires the tpu_inference plugin and a vLLM TPU platform")
    return False


def tpu_layout(args):
    import jax

    devices = jax.local_devices(backend="tpu")
    tp = args.tensor_parallel_size or 1
    dp = args.data_parallel_size or len(devices) // tp
    if dp < 1 or tp * dp > len(devices):
        raise ValueError(f"TP={tp}, DP={dp} does not fit the {len(devices)} local TPU devices")
    return tp, dp, [int(device.id) for device in devices[:tp * dp]]


def patch_tpu_cleanup():
    """Some vLLM versions assume the TPU model wrapper is a torch Module, and
    tpu_inference._sync_hosts assumes jax.process_count() > 1 implies multi-host vLLM."""
    try:
        import tpu_inference.runner.compilation_manager as _cm
        _cm._sync_hosts = lambda name: None
    except Exception:
        pass

    from vllm.v1.engine.llm_engine import LLMEngine

    cleanup = getattr(LLMEngine, "_cleanup_instance_caches", None)
    if cleanup is None or getattr(cleanup, "_opd_tpu_safe", False):
        return

    def safe_cleanup(model_ref):
        try:
            return cleanup(model_ref)
        except AttributeError as error:
            if error.name != "modules" or type(error.obj).__name__ != "VllmModelWrapper":
                raise

    safe_cleanup._opd_tpu_safe = True
    LLMEngine._cleanup_instance_caches = staticmethod(safe_cleanup)


def configure_eval_parallelism(args):
    if is_tpu():
        # An explicit replica count lets Ray start before libtpu creates threads.
        if args.data_parallel_size is None:
            _, args.data_parallel_size, _ = tpu_layout(args)
        elif args.data_parallel_size < 1 or (args.tensor_parallel_size is not None and args.tensor_parallel_size < 1):
            raise ValueError("TP and DP must be positive")
        args.gpus = args.data_parallel_size
        return True
    if args.tensor_parallel_size is not None or args.data_parallel_size is not None:
        raise ValueError("--tp and --dp require the TPU evaluation backend")
    return False

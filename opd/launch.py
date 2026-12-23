"""Launch MOPD with automatic output paths and a console log for each run."""

import math
import os
import sys

from opd.mopd import parser
from opd.runtime import configure_mopd_outputs


def _local_tpu_device_nodes() -> int:
    """Count Linux TPU character device nodes without opening libtpu."""
    from pathlib import Path
    accel = list(Path("/dev").glob("accel[0-9]*"))
    if accel:
        return len(accel)
    vfio = [p for p in Path("/dev/vfio").glob("[0-9]*")] if Path("/dev/vfio").is_dir() else []
    if vfio:
        return len(vfio)
    return 0


def _default_tpu_chips() -> int:
    """Infer physical TPU chip count from GKE TPU bounds, worker host list, or local TPU device nodes."""
    pair_hosts = (os.environ.get("MOPD_PAIR_HOSTNAMES") or os.environ.get("TPU_WORKER_HOSTNAMES") or "").strip()
    chip_bounds = os.environ.get("TPU_CHIPS_PER_HOST_BOUNDS", "").strip()
    try:
        if chip_bounds:
            chips_per_host = math.prod(int(x) for x in chip_bounds.split(",") if x.strip())
        else:
            local_nodes = _local_tpu_device_nodes()
            chips_per_host = local_nodes if local_nodes > 0 else 4
        if pair_hosts:
            hosts = len([h for h in pair_hosts.split(",") if h.strip()])
            return max(1, hosts * chips_per_host)
        host_bounds = os.environ.get("TPU_HOST_BOUNDS", "").strip()
        hosts = math.prod(int(x) for x in host_bounds.split(",") if x.strip()) if host_bounds else 1
        return max(1, hosts * chips_per_host)
    except ValueError:
        return 8


def configure_gpus(args):
    """Use the selected device list, without probing GPUs or loading CUDA."""
    if args.command in {"train", "eval", "eval-batch"}:
        from opd.benchmarks.devices import is_tpu
        if os.environ.get("OPD_REQUIRE_TPU") == "1" or is_tpu():
            if args.command == "train" and args.gpus is None:
                args.gpus = _default_tpu_chips()
            return
    visible = os.environ.get("GPU_ID", os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    devices = [device.strip() for device in visible.split(",")]
    if any(not device or not (device.isdecimal() or device.startswith(("GPU-", "MIG-"))) for device in devices):
        raise ValueError("GPU_ID / CUDA_VISIBLE_DEVICES must list GPU indices or UUIDs, e.g. 0,1; no GPU is selected by an empty value or -1")
    if len(set(devices)) != len(devices):
        raise ValueError("GPU_ID / CUDA_VISIBLE_DEVICES contains duplicate devices")
    if args.gpus is None:
        args.gpus = len(devices)
    if args.gpus > len(devices):
        raise ValueError(f"--gpus {args.gpus} exceeds the {len(devices)} selected devices ({visible})")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    argument_parser = parser(default_gpus=None)
    args = argument_parser.parse_args(argv)
    command = [sys.executable, "-B", "-m", "opd.mopd", *argv]
    if args.command not in {"train", "eval", "eval-batch"}:
        os.execv(command[0], command)
    try:
        configure_gpus(args)
        log = configure_mopd_outputs(args)
    except ValueError as error:
        argument_parser.error(str(error))
    # Pass the resolved name explicitly so an automatically named run uses the
    # same name in its results, checkpoints and log, including during dry-run.
    if args.gpus is not None:
        command += ["--gpus", str(args.gpus)]
    command += ["--run-name", args.run_name, "--output-dir", args.output_dir]
    if args.command == "train":
        command += ["--checkpoint-dir", args.checkpoint_dir]
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"Console log: {log}", flush=True)
    # A shell pipeline captures native libraries and child processes too.
    # Arguments are positional and the log path is an environment value: none
    # of the user-provided text is interpreted as shell source code.
    os.execvpe("bash", ["bash", "-o", "pipefail", "-c",
                       '"$@" 2>&1 | tee -a -- "$OPD_LOG_FILE"',
                       "mopd", *command], dict(os.environ, OPD_LOG_FILE=str(log)))


if __name__ == "__main__":
    main()

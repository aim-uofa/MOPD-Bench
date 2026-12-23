#!/usr/bin/env python3
"""Import-only CPU validation of the independent environment; no model loading."""
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

root = Path(__file__).resolve().parents[2]
prefix = root / "conda-envs" / "mopd_eval"
if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("Environment validation must run with CUDA_VISIBLE_DEVICES=''")
packages = {
    "torch": "torch", "transformers": "transformers", "vllm": "vllm",
    "ray": "ray", "tensordict": "tensordict", "numpy": "numpy",
    "flash-attn": "flash_attn", "fla-core": "fla",
    "flash-linear-attention": None, "causal-conv1d": "causal_conv1d",
    "faiss-gpu": "faiss", "datasets": "datasets", "pyarrow": "pyarrow",
    "hydra-core": "hydra", "sdar": "verl", "alfworld": "alfworld",
    "gymnasium": "gymnasium", "spacy": "spacy", "pyserini": None,
    "skyrl-gym": "skyrl_gym", "peft": "peft", "accelerate": "accelerate",
}
report = {
    "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "prefix": str(prefix), "python_executable": sys.executable,
    "python_prefix": sys.prefix, "python_version": platform.python_version(),
    "gpu_tasks_started": False, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "sys_path": sys.path, "packages": {}, "source": {},
    "validation_scope": "CPU package imports, new-project agent_system dependency, and prefix isolation; no GPU/model/training validation",
}
source = prefix / ".mopd_eval-environment.json"
if source.exists():
    report["source"] = json.loads(source.read_text())
for distribution, module in packages.items():
    result = {}
    try:
        result["version"] = importlib.metadata.version(distribution)
        if module:
            imported = importlib.import_module(module)
            result["module_file"] = getattr(imported, "__file__", None)
            result["import_ok"] = True
        else:
            result["import_ok"] = None
            result["check"] = "distribution metadata; shared namespace or optional JVM backend"
    except Exception as exc:
        result.update(import_ok=False, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    report["packages"][distribution] = result
    print(distribution, result.get("version"), "import_ok=", result.get("import_ok"), result.get("error", ""), flush=True)
report["prefix_isolated"] = Path(sys.prefix).resolve() == prefix.resolve()
external = []
for key, value in report["packages"].items():
    module_file = value.get("module_file")
    if module_file and root not in Path(module_file).resolve().parents:
        external.append({"distribution": key, "module_file": module_file})
report["external_package_imports"] = external
mapped_files = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                       if line.split()[-1].startswith("/")})
report["external_environment_native_dependencies"] = [path for path in mapped_files
    if any(part in path for part in ("/conda-envs/", "/miniconda", "/anaconda"))
    and not Path(path).is_relative_to(prefix)]
java = subprocess.run([str(prefix / "bin/java"), "-version"], capture_output=True, text=True, timeout=30)
report["java"] = {"executable": str(prefix / "bin/java"), "returncode": java.returncode,
                  "version_output": java.stderr.strip(), "java_tool_options": os.environ.get("JAVA_TOOL_OPTIONS")}
report["ok"] = report["prefix_isolated"] and not external and not report["external_environment_native_dependencies"] and java.returncode == 0 and not any(
    entry.get("import_ok") is False for entry in report["packages"].values()
)
target = root / "environment_report.json"
temporary = target.with_suffix(".json.tmp")
temporary.write_text(json.dumps(report, indent=2) + "\n")
temporary.replace(target)
print("Environment report:", target, "ok=", report["ok"], flush=True)
raise SystemExit(0 if report["ok"] else 1)

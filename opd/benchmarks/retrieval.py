"""Explicit launch/health operations for the project's genuine E5/FAISS service."""

import argparse
import http.client
import json
import os
from pathlib import Path
import runpy
import sys
import urllib.error
import urllib.request
from urllib.parse import urlparse


def check_retriever(url: str, timeout: float = 30.0, query: str = "What is the capital of France?") -> dict:
    request = urllib.request.Request(
        url, data=json.dumps({"query": query, "topk": 1, "return_scores": True}).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        # Local retrieval must not be sent to an outbound HTTP proxy/SSH tunnel.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if urlparse(url).hostname in {"127.0.0.1", "localhost", "::1"} else urllib.request.build_opener()
        with opener.open(request, timeout=timeout) as response:
            payload = json.load(response)
        groups = payload.get("result")
        if not isinstance(groups, list) or not groups or not isinstance(groups[0], list) or not groups[0]:
            raise ValueError("response contains no retrieved documents")
        document = groups[0][0].get("document", {})
        if not isinstance(document.get("contents"), str) or not document["contents"].strip():
            raise ValueError("response document has no nonempty contents")
    except (OSError, http.client.HTTPException, ValueError, TypeError, AttributeError, KeyError) as exc:
        raise RuntimeError(f"Real Search-R1 retriever failed at {url}: {exc}") from exc
    return {"url": url, "status": "ready", "documents": len(groups[0]),
            "faiss_device": payload.get("faiss_device"),
            "probe": "real retrieval request, nonempty contents verified"}


def retriever_command(project_root: str | Path, *, python: str | None = None, port: int = 18081,
                      faiss_gpu: bool = True) -> list[str]:
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    command = [python or sys.executable, "-m", "opd.benchmarks.retrieval", "serve",
               "--project-root", str(Path(project_root).expanduser().resolve()), "--port", str(port)]
    command.append("--faiss-gpu" if faiss_gpu else "--faiss-cpu")
    return command


def retriever_environment(environ: dict[str, str] | None = None) -> dict[str, str]:
    """Prepare a child environment before numerical libraries can initialize."""
    environment = dict(os.environ if environ is None else environ)
    threads = int(environment.get("AGENTIC_OPD_RETRIEVER_THREADS", "8"))
    if threads < 1:
        raise ValueError("AGENTIC_OPD_RETRIEVER_THREADS must be positive")
    # FAISS can nest OpenMP and BLAS workers on high-core-count hosts. Bound
    # these before importing NumPy/FAISS; otherwise OpenBLAS can abort on its
    # first full-index query after an apparently successful server startup.
    environment.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                       OMP_NUM_THREADS=str(threads), AGENTIC_OPD_RETRIEVER_THREADS=str(threads))
    return environment


def _isolated_service_environment(root: Path) -> None:
    from opd.runtime import configure_paths
    configure_paths(root)
    sys.dont_write_bytecode = True
    os.environ.update(retriever_environment())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["serve", "health"])
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--url")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--faiss-gpu", dest="faiss_gpu", action="store_true",
                      help="Search the FAISS index on visible GPUs (default)")
    mode.add_argument("--faiss-cpu", dest="faiss_gpu", action="store_false",
                      help="Use a CPU FAISS index; E5 uses CUDA when available, otherwise CPU")
    parser.set_defaults(faiss_gpu=True)
    args = parser.parse_args()
    if args.action == "health":
        print(json.dumps(check_retriever(args.url or f"http://127.0.0.1:{args.port}/retrieve"), indent=2))
        return
    root = args.project_root.expanduser().resolve()
    _isolated_service_environment(root)
    from .assets import validate_benchmark_assets
    validate_benchmark_assets("searchqa", root)
    code_root = Path(__file__).resolve().parents[2]
    script = code_root / "examples/search/retriever/retrieval_server.py"
    # Foreground process: the caller owns its PID and logs. No existing service is stopped.
    sys.argv = [str(script), "--index_path", str(root / "data/searchR1/e5_Flat.index"),
                "--corpus_path", str(root / "data/searchR1/corpus_arrow"),
                "--retriever_model", str(root / "models/e5-base-v2"),
                "--retriever_name", "e5", "--topk", "3", "--port", str(args.port)]
    if args.faiss_gpu:
        sys.argv.append("--faiss_gpu")
    else:
        sys.argv.append("--faiss_cpu")
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()

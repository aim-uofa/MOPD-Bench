"""Own only services started by this invocation; never stop existing processes."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.parse import urlparse

from opd.benchmarks.retrieval import check_retriever, retriever_command, retriever_environment


class RetrieverService:
    def __init__(self, project_root, url="http://127.0.0.1:18081/retrieve", timeout=1800, *, faiss_gpu=True):
        self.root = Path(project_root)
        self.url = url
        self.timeout = timeout
        self.faiss_gpu = faiss_gpu
        self.process = None
        self.stream = None

    def start(self):
        try:
            health = check_retriever(self.url, timeout=5)
        except RuntimeError:
            pass
        else:
            self._check_mode(health)
            print(f"Reusing {health['faiss_device'].upper()} FAISS retriever: {self.url}", flush=True)
            return self
        parsed = urlparse(self.url)
        if parsed.hostname not in {"127.0.0.1", "localhost"}:
            raise RuntimeError(f"Configured external retriever is unavailable: {self.url}")
        port = parsed.port or 80
        with socket.socket() as probe:
            # Match the server's restart behavior: closed connections in
            # TIME_WAIT must not look like a live, unhealthy listener.
            # SO_REUSEADDR still rejects a port with an active TCP listener.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                with socket.socket() as fallback:
                    fallback.bind(("127.0.0.1", 0))
                    free_port = int(fallback.getsockname()[1])
                old_port = port
                port = free_port
                self.url = f"{parsed.scheme or 'http'}://{parsed.hostname}:{port}{parsed.path or '/retrieve'}"
                print(
                    f"[RetrieverService] Port {old_port} is occupied by a non-retriever socket; "
                    f"relocated local retriever to {self.url}",
                    flush=True,
                )
        directory = self.root / "logs/retriever"
        directory.mkdir(parents=True, exist_ok=True)
        stamp = f"{time.strftime('%Y%m%d_%H%M%S')}_{socket.gethostname()}_{os.getpid()}"
        log = directory / f"{stamp}.log"
        self.stream = log.open("w")
        command = retriever_command(self.root, python=sys.executable, port=port, faiss_gpu=self.faiss_gpu)
        environment = retriever_environment()
        self.process = subprocess.Popen(command, stdout=self.stream, stderr=subprocess.STDOUT, env=environment)
        (directory / f"{stamp}.json").write_text(json.dumps({"pid": self.process.pid, "owner_pid": os.getpid(), "command": command, "log": str(log),
            "faiss_device": "gpu" if self.faiss_gpu else "cpu", "cuda_visible_devices": environment.get("CUDA_VISIBLE_DEVICES"),
            "thread_environment": {key: environment[key] for key in
                ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS", "AGENTIC_OPD_RETRIEVER_THREADS")}}) + "\n")
        print(f"Starting project retriever PID {self.process.pid}; log: {log}", flush=True)
        begin = time.monotonic()
        try:
            while time.monotonic() - begin < self.timeout:
                if self.process.poll() is not None:
                    raise RuntimeError(f"Retriever exited {self.process.returncode}; see {log}")
                try:
                    health = check_retriever(self.url, timeout=5)
                except RuntimeError:
                    time.sleep(1)
                else:
                    self._check_mode(health)
                    print(f"{health['faiss_device'].upper()} FAISS retriever ready: {self.url}", flush=True)
                    return self
            raise TimeoutError(f"Retriever is still not ready after {self.timeout}s; see {log}")
        except BaseException:
            self.close()
            raise

    def _check_mode(self, health):
        expected = "gpu" if self.faiss_gpu else "cpu"
        actual = health.get("faiss_device")
        if actual != expected:
            raise RuntimeError(
                f"Retriever at {self.url} reports FAISS device {actual!r}; expected {expected!r}. "
                "Stop the existing service yourself and restart it with the updated "
                "scripts/start_search_retriever.sh, or select a different --search-url. "
                "The existing process was not changed."
            )

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)
        if self.stream is not None:
            self.stream.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *args):
        self.close()

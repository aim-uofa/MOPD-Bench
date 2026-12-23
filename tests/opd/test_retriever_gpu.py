"""GPU launch selection and thread ownership, without allocating a GPU."""

import asyncio
import io
import json
import sys
import threading
import time

import httpx
import numpy as np
import pytest

from opd.benchmarks import retrieval
from opd.training.services import RetrieverService


@pytest.mark.parametrize("gpu,flag", [(True, "--faiss-gpu"), (False, "--faiss-cpu")])
def test_retriever_command_selects_explicit_mode(tmp_path, gpu, flag):
    command = retrieval.retriever_command(tmp_path, faiss_gpu=gpu)
    assert command[-1] == flag
    assert retrieval.retriever_command(tmp_path)[-1] == "--faiss-gpu"


@pytest.mark.parametrize("options,forwarded", [([], "--faiss_gpu"),
                                               (["--faiss-gpu"], "--faiss_gpu"),
                                               (["--faiss-cpu"], "--faiss_cpu")])
def test_project_cli_forwards_mode_to_server(monkeypatch, tmp_path, options, forwarded):
    import opd.benchmarks.assets
    calls = []
    monkeypatch.setattr(sys, "argv", ["retrieval", "serve", "--project-root", str(tmp_path), *options])
    monkeypatch.setattr(retrieval, "_isolated_service_environment", lambda root: None)
    monkeypatch.setattr(opd.benchmarks.assets, "validate_benchmark_assets", lambda *args: None)
    monkeypatch.setattr(retrieval.runpy, "run_path", lambda *args, **kwargs: calls.append(list(sys.argv)))
    retrieval.main()
    assert calls[0][-1] == forwarded


def test_health_probe_reports_real_service_mode(monkeypatch):
    payload = {"result": [[{"document": {"contents": "A retrieved document"}, "score": 1.0}]],
               "faiss_device": "gpu"}
    class Opener:
        def open(self, request, timeout):
            assert json.loads(request.data)["query"]
            return io.BytesIO(json.dumps(payload).encode())
    monkeypatch.setattr(retrieval.urllib.request, "build_opener", lambda *args: Opener())
    assert retrieval.check_retriever("http://127.0.0.1:18081/retrieve")["faiss_device"] == "gpu"


@pytest.mark.parametrize("device", ["cpu", None])
def test_gpu_launcher_rejects_existing_cpu_or_unknown_service(monkeypatch, tmp_path, device):
    import opd.training.services as services
    monkeypatch.setattr(services, "check_retriever", lambda *args, **kwargs: {"faiss_device": device})
    monkeypatch.setattr(services.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("Must not replace existing service"))
    with pytest.raises(RuntimeError, match="expected 'gpu'"):
        RetrieverService(tmp_path).start()


def test_existing_gpu_service_is_reused_without_ownership(monkeypatch, tmp_path):
    import opd.training.services as services
    monkeypatch.setattr(services, "check_retriever", lambda *args, **kwargs: {"faiss_device": "gpu"})
    service = RetrieverService(tmp_path).start()
    assert service.process is None
    service.close()


@pytest.mark.parametrize("gpu", [True, False])
def test_concurrent_http_queries_keep_resources_on_one_worker(monkeypatch, gpu):
    from examples.search.retriever import retrieval_server as server
    events = []
    active = 0
    peak = 0
    main_thread = threading.get_ident()
    monkeypatch.setenv("AGENTIC_OPD_RETRIEVER_THREADS", "3")
    monkeypatch.setattr(server.faiss, "omp_set_num_threads",
                        lambda n: events.append(("threads", threading.get_ident(), n)))

    class Retriever:
        def __init__(self, config):
            events.append(("init", threading.get_ident(), None))

        def search(self, query, num, return_score):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            events.append(("search", threading.get_ident(), query))
            try:
                time.sleep(.002)
                if query == "fail":
                    raise ValueError("search failed")
                docs = [{"contents": f"{query}:{num}"}]
                return (docs, [0.5]) if return_score else docs
            finally:
                active -= 1

        def __del__(self):
            events.append(("release", threading.get_ident(), None))

    async def exercise():
        app = server.create_app(server.Config(faiss_gpu=gpu, retrieval_topk=3), Retriever)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                                         base_url="http://test") as client:
                responses = await asyncio.gather(*[
                    client.post("/retrieve", json={"query": str(i), "return_scores": True}) for i in range(32)
                ])
                for i, response in enumerate(responses):
                    assert response.status_code == 200
                    assert response.json() == {"result": [[{"document": {"contents": f"{i}:3"}, "score": .5}]],
                                                "faiss_device": "gpu" if gpu else "cpu"}
                assert (await client.post("/retrieve", json={"query": "fail"})).status_code == 500
                response = await client.post("/retrieve", json={"query": "after", "topk": 1})
                assert response.json()["result"] == [[{"contents": "after:1"}]]

    asyncio.run(exercise())
    assert peak == 1
    assert {event[1] for event in events} == {events[0][1]}
    assert events[0] == ("threads", events[0][1], 3)
    assert events[0][1] != main_thread
    assert events[-1][0] == "release"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux GCS FUSE mount table")
def test_large_index_mount_selection(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from examples.search.retriever import retrieval_server as server

    mounts = tmp_path / "mounts"
    volume = tmp_path / "bucket"
    path = volume / "run/e5.index"
    stat = Path.stat
    size = 5 * 1024**3
    def index_stat(self, *args, **kwargs):
        return SimpleNamespace(st_size=size) if self == path else stat(self, *args, **kwargs)
    monkeypatch.setattr(Path, "stat", index_stat)
    mounts.write_text(f"vol {volume} fuse rw 0 0\n")
    assert server._gcs_index_location(path, mounts) == ("vol", "run/e5.index")
    mounts.write_text(f"vol {volume} fuse rw 0 0\nlocal {volume}/run ext4 rw 0 0\n")
    assert server._gcs_index_location(path, mounts) is None
    mounts.write_text(f"vol {volume} fuse.gcsfuse rw 0 0\n")
    size = 4 * 1024**3
    assert server._gcs_index_location(path, mounts) is None


def test_gcs_ranges_reconstruct_faiss_without_reading_the_mount():
    from types import SimpleNamespace
    from examples.search.retriever import retrieval_server as server

    faiss = server.faiss
    index = faiss.IndexFlatL2(2)
    vectors = np.array([[2, 3], [5, 8]], dtype="float32")
    index.add(vectors)
    serialized = faiss.serialize_index(index).tobytes()
    ranges = []

    def download(*, start, end, raw_download, if_generation_match, timeout):
        assert raw_download and if_generation_match == 23 and timeout > 0
        ranges.append((start, end))
        return serialized[start:end + 1]

    blob = SimpleNamespace(size=len(serialized), generation=23, download_as_bytes=download)
    loaded = server._download_index(blob, chunk_size=13)
    np.testing.assert_array_equal(loaded.reconstruct_n(0, 2), vectors)
    assert sorted(ranges) == [(i, min(i + 13, len(serialized)) - 1) for i in range(0, len(serialized), 13)]
    blob.download_as_bytes = lambda **kwargs: b"x"
    with pytest.raises(OSError, match="Incomplete GCS index range"):
        server._download_index(blob, chunk_size=13)


def test_index_reader_uses_gcs_and_falls_back_on_error(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from google.cloud import storage
    from examples.search.retriever import retrieval_server as server

    path = str(tmp_path / "local.index")
    server.faiss.write_index(server.faiss.IndexFlatL2(3), path)
    blob = Mock(size=server.os.path.getsize(path), generation=7)
    with open(path, "rb") as stream:
        blob.download_as_bytes.return_value = stream.read()
    client = Mock()
    client.bucket.return_value.get_blob.return_value = blob
    monkeypatch.setattr(storage, "Client", lambda: client)
    monkeypatch.setattr(server, "_gcs_index_location", lambda path: ("bucket", "dir/index"))
    native_read = server.faiss.read_index
    def read_memory(reader, *args):
        assert not isinstance(reader, (str, server.os.PathLike)), "Streamed index was opened via mount"
        return native_read(reader, *args)

    with monkeypatch.context() as patch:
        patch.setattr(server.faiss, "read_index", read_memory)
        assert server._read_faiss_index(path, prefer_gcs_stream=True).d == 3
    client.bucket.assert_called_once_with("bucket")
    client.bucket.return_value.get_blob.assert_called_once_with("dir/index")
    client.close.assert_called_once()
    blob.download_as_bytes.side_effect = OSError("unavailable")
    assert server._read_faiss_index(path, prefer_gcs_stream=True).d == 3


def test_index_reader_keeps_local_and_gpu_reads(monkeypatch, tmp_path):
    from examples.search.retriever import retrieval_server as server

    path = str(tmp_path / "small.index")
    server.faiss.write_index(server.faiss.IndexFlatL2(3), path)
    assert server._read_faiss_index(path, prefer_gcs_stream=True).d == 3
    monkeypatch.setattr(server, "_gcs_index_location", lambda *args: pytest.fail("GPU probed the FUSE mount"))
    assert server._read_faiss_index(path).d == 3


def test_gpu_mode_fails_before_loading_index_if_no_gpu(monkeypatch):
    from examples.search.retriever import retrieval_server as server
    monkeypatch.setattr(server.faiss, "get_num_gpus", lambda: 0)
    monkeypatch.setattr(server.faiss, "read_index", lambda *args: pytest.fail("No CPU fallback"))
    with pytest.raises(RuntimeError, match="visible CUDA GPU"):
        server.DenseRetriever(server.Config(faiss_gpu=True))


@pytest.mark.parametrize("metric", ["ip", "l2"])
@pytest.mark.parametrize("count", [0, 19])
def test_single_gpu_flat_load_preserves_vectors_and_ids(monkeypatch, metric, count):
    from examples.search.retriever import retrieval_server as server
    faiss = server.faiss
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((count, 8)).astype("float32")
    cpu_index = faiss.IndexFlatIP(8) if metric == "ip" else faiss.IndexFlatL2(8)
    cpu_index.add(vectors)
    additions = []

    def clone_empty(index, co):
        assert index.ntotal == 0  # A populated clone reintroduces the OOM.
        assert co.useFloat16 and co.shard
        result = faiss.IndexFlat(index.d, index.metric_type)
        add = result.add

        def bounded_add(batch):
            assert len(batch) <= 7
            additions.append(len(batch))
            add(batch)

        result.add = bounded_add
        return result

    monkeypatch.setattr(faiss, "get_num_gpus", lambda: 1)
    monkeypatch.setattr(faiss, "index_cpu_to_all_gpus", clone_empty)
    loaded = server._clone_faiss_index_to_gpu(cpu_index, chunk_size=7)
    assert additions == ([7, 7, 5] if count else [])
    np.testing.assert_array_equal(loaded.reconstruct_n(0, count), vectors)
    queries = rng.standard_normal((3, 8)).astype("float32")
    expected_scores, expected_ids = cpu_index.search(queries, 3)
    scores, ids = loaded.search(queries, 3)
    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_array_equal(scores, expected_scores)


@pytest.mark.parametrize("gpus,flat", [(2, True), (1, False)])
def test_gpu_clone_preserves_sharded_and_nonflat_paths(monkeypatch, gpus, flat):
    from examples.search.retriever import retrieval_server as server
    faiss = server.faiss
    index = faiss.IndexFlatIP(8) if flat else faiss.IndexIDMap(faiss.IndexFlatIP(8))
    result = object()

    def clone(original, co):
        assert original is index
        assert co.useFloat16 and co.shard
        return result

    monkeypatch.setattr(faiss, "get_num_gpus", lambda: gpus)
    monkeypatch.setattr(faiss, "index_cpu_to_all_gpus", clone)
    assert server._clone_faiss_index_to_gpu(index) is result

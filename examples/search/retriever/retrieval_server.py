import json
import warnings
from typing import List, Optional
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, closing
import os
from pathlib import Path

import faiss
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
import datasets

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel


def load_corpus(corpus_path: str):
    if Path(corpus_path).is_dir():
        # A portable Dataset.save_to_disk export, memory-mapped in source order.
        # No HF cache fingerprint, extraction, or network access is involved.
        return datasets.load_from_disk(corpus_path, keep_in_memory=False)
    if os.environ.get("AGENTIC_OPD_OFFLINE") == "1":
        raise FileNotFoundError(f"Expected the prepared corpus_arrow directory: {corpus_path}")
    corpus = datasets.load_dataset("json", data_files=corpus_path, split="train", num_proc=4)
    return corpus


def read_jsonl(file_path):
    data = []
    with open(file_path, "r") as f:
        for line in f:
            data.append(json.loads(line))
    return data


def load_docs(corpus, doc_idxs):
    results = [corpus[int(idx)] for idx in doc_idxs]
    return results


def load_model(model_path: str, use_fp16: bool = False):
    # model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if device.type == "cpu":
        model.float()
    elif use_fp16:
        model.half()
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    return model, tokenizer, device


def pooling(pooler_output, last_hidden_state, attention_mask=None, pooling_method="mean"):
    if pooling_method == "mean":
        last_hidden = last_hidden_state.masked_fill(~attention_mask[..., None].bool(), 0.0)
        return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
    elif pooling_method == "cls":
        return last_hidden_state[:, 0]
    elif pooling_method == "pooler":
        return pooler_output
    else:
        raise NotImplementedError("Pooling method not implemented!")


class Encoder:
    def __init__(self, model_name, model_path, pooling_method, max_length, use_fp16):
        self.model_name = model_name
        self.model_path = model_path
        self.pooling_method = pooling_method
        self.max_length = max_length
        self.use_fp16 = use_fp16

        self.model, self.tokenizer, self.device = load_model(model_path=model_path, use_fp16=use_fp16)
        self.model.eval()

    @torch.no_grad()
    def encode(self, query_list: List[str], is_query=True) -> np.ndarray:
        # processing query for different encoders
        if isinstance(query_list, str):
            query_list = [query_list]

        if "e5" in self.model_name.lower():
            if is_query:
                query_list = [f"query: {query}" for query in query_list]
            else:
                query_list = [f"passage: {query}" for query in query_list]

        if "bge" in self.model_name.lower():
            if is_query:
                query_list = [
                    f"Represent this sentence for searching relevant passages: {query}" for query in query_list
                ]

        inputs = self.tokenizer(
            query_list, max_length=self.max_length, padding=True, truncation=True, return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        if "T5" in type(self.model).__name__:
            # T5-based retrieval model
            decoder_input_ids = torch.zeros((inputs["input_ids"].shape[0], 1), dtype=torch.long).to(
                inputs["input_ids"].device
            )
            output = self.model(**inputs, decoder_input_ids=decoder_input_ids, return_dict=True)
            query_emb = output.last_hidden_state[:, 0, :]
        else:
            output = self.model(**inputs, return_dict=True)
            query_emb = pooling(
                output.pooler_output, output.last_hidden_state, inputs["attention_mask"], self.pooling_method
            )
            if "dpr" not in self.model_name.lower():
                query_emb = torch.nn.functional.normalize(query_emb, dim=-1)

        query_emb = query_emb.detach().cpu().numpy()
        query_emb = query_emb.astype(np.float32, order="C")

        return query_emb


class BaseRetriever:
    def __init__(self, config):
        self.config = config
        self.retrieval_method = config.retrieval_method
        self.topk = config.retrieval_topk

        self.index_path = config.index_path
        self.corpus_path = config.corpus_path

    def _search(self, query: str, num: int, return_score: bool):
        raise NotImplementedError

    def _batch_search(self, query_list: List[str], num: int, return_score: bool):
        raise NotImplementedError

    def search(self, query: str, num: int = None, return_score: bool = False):
        return self._search(query, num, return_score)

    def batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        return self._batch_search(query_list, num, return_score)


class BM25Retriever(BaseRetriever):
    def __init__(self, config):
        super().__init__(config)
        from pyserini.search.lucene import LuceneSearcher

        self.searcher = LuceneSearcher(self.index_path)
        self.contain_doc = self._check_contain_doc()
        if not self.contain_doc:
            self.corpus = load_corpus(self.corpus_path)
        self.max_process_num = 8

    def _check_contain_doc(self):
        return self.searcher.doc(0).raw() is not None

    def _search(self, query: str, num: int = None, return_score: bool = False):
        if num is None:
            num = self.topk
        hits = self.searcher.search(query, num)
        if len(hits) < 1:
            if return_score:
                return [], []
            else:
                return []
        scores = [hit.score for hit in hits]
        if len(hits) < num:
            warnings.warn("Not enough documents retrieved!")
        else:
            hits = hits[:num]

        if self.contain_doc:
            all_contents = [json.loads(self.searcher.doc(hit.docid).raw())["contents"] for hit in hits]
            results = [
                {
                    "title": content.split("\n")[0].strip('"'),
                    "text": "\n".join(content.split("\n")[1:]),
                    "contents": content,
                }
                for content in all_contents
            ]
        else:
            results = load_docs(self.corpus, [hit.docid for hit in hits])

        if return_score:
            return results, scores
        else:
            return results

    def _batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        results = []
        scores = []
        for query in query_list:
            item_result, item_score = self._search(query, num, True)
            results.append(item_result)
            scores.append(item_score)
        if return_score:
            return results, scores
        else:
            return results


def _clone_faiss_index_to_gpu(cpu_index, chunk_size=65536):
    """Bound FP32/FP16 conversion buffers when loading a single-GPU Flat index."""
    from types import SimpleNamespace
    co = faiss.GpuMultipleClonerOptions() if hasattr(faiss, "GpuMultipleClonerOptions") else SimpleNamespace()
    co.useFloat16 = True
    co.shard = True
    if faiss.get_num_gpus() != 1 or not isinstance(cpu_index, faiss.IndexFlat):
        return faiss.index_cpu_to_all_gpus(cpu_index, co=co)
    if chunk_size < 1:
        raise ValueError("FAISS loading chunk size must be positive")

    # Cloning the full Flat index converts all vectors at once on the GPU.
    # Start empty so only one chunk needs FP32 input and FP16 conversion space.
    empty_index = faiss.IndexFlat(cpu_index.d, cpu_index.metric_type)
    empty_index.metric_arg = cpu_index.metric_arg
    gpu_index = faiss.index_cpu_to_all_gpus(empty_index, co=co)
    print(f"FAISS single-GPU Flat index: loading {cpu_index.ntotal} vectors; chunk_size={chunk_size}", flush=True)
    for start in range(0, cpu_index.ntotal, chunk_size):
        count = min(chunk_size, cpu_index.ntotal - start)
        vectors = cpu_index.reconstruct_n(start, count)
        gpu_index.add(vectors)
        del vectors
        if (start // chunk_size + 1) % 32 == 0 or start + count == cpu_index.ntotal:
            print(f"FAISS index loading: {start + count}/{cpu_index.ntotal} vectors", flush=True)
    if gpu_index.ntotal != cpu_index.ntotal:
        raise RuntimeError(f"FAISS index loading incomplete: {gpu_index.ntotal}/{cpu_index.ntotal} vectors")
    return gpu_index


def _gcs_index_location(path, mounts_path=Path("/proc/mounts"), mountinfo_path=None):
    """Identify a large index on a Linux GCS FUSE volume without hardcoded mount names."""
    path = Path(path).resolve()
    if not mounts_path.is_file() or path.stat().st_size <= 4 * 1024**3:
        return None
    root_override = os.environ.get("OPD_GCSFUSE_ROOT", "").strip()
    mi = mountinfo_path if mountinfo_path is not None else (Path("/proc/self/mountinfo") if mounts_path == Path("/proc/mounts") else None)
    if not root_override and mi is not None and mi.is_file():
        best = None
        for line in mi.read_text().splitlines():
            if " - " not in line:
                continue
            lhs, rhs = line.split(" - ", 1)
            lp, rp = lhs.split(), rhs.split()
            if len(lp) >= 5 and len(rp) >= 2:
                fs_root, mp = lp[3], Path(lp[4])
                fstype, source = rp[0], rp[1]
                if path.is_relative_to(mp) and (best is None or mp.is_relative_to(best[0])):
                    best = (mp, source, fstype, fs_root)
        if best and best[2] in {"fuse", "fuse.gcsfuse"}:
            sub = Path(best[3].lstrip("/"))
            rel = path.relative_to(best[0])
            return best[1], (sub / rel).as_posix() if str(sub) not in ("", ".") else rel.as_posix()
    # Nested mounts override their parents, including local filesystems.
    mount = None
    with mounts_path.open() as mounts:
        for line in mounts:
            parts = line.split()
            if len(parts) < 3:
                continue
            source, mountpoint, filesystem = parts[0], Path(parts[1]), parts[2]
            if path.is_relative_to(mountpoint) and (mount is None or mountpoint.is_relative_to(mount[0])):
                mount = (mountpoint, source, filesystem)
    if mount and mount[2] in {"fuse", "fuse.gcsfuse"}:
        root_override = os.environ.get("OPD_GCSFUSE_ROOT", "").strip()
        bucket_root = (
            Path(os.path.abspath(root_override))
            if root_override and path.is_relative_to(Path(os.path.abspath(root_override)))
            else mount[0]
        )
        return mount[1], path.relative_to(bucket_root).as_posix()
    return None


def _download_index(blob, chunk_size=64 * 1024**2):
    # Keep the entire index in RAM. Every range must come from the same object generation.
    size = blob.size
    buffer = np.empty(size, dtype=np.uint8)

    def fetch(start):
        stop = min(start + chunk_size, size)
        data = blob.download_as_bytes(start=start, end=stop - 1, raw_download=True,
                                      if_generation_match=blob.generation, timeout=180)
        if len(data) != stop - start:
            raise IOError(f"Incomplete GCS index range [{start}, {stop}): received {len(data)} bytes")
        buffer[start:stop] = np.frombuffer(data, dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=24) as pool:
        list(pool.map(fetch, range(0, size, chunk_size)))
    return faiss.deserialize_index(buffer)


def _read_faiss_index(index_path, *, prefer_gcs_stream=False):
    if prefer_gcs_stream:
        try:
            location = _gcs_index_location(index_path)
            if location:
                from google.cloud import storage
                from requests.adapters import HTTPAdapter

                bucket, key = location
                with closing(storage.Client()) as client:
                    client._http.mount("https://", HTTPAdapter(pool_connections=32, pool_maxsize=32))
                    blob = client.bucket(bucket).get_blob(key)
                    if blob is None:
                        raise FileNotFoundError(f"gs://{bucket}/{key}")
                    if blob.size != os.path.getsize(index_path):
                        raise ValueError(f"GCS object size differs from the mounted index: gs://{bucket}/{key}")
                    print(f"Streaming gs://{bucket}/{key} ({blob.size / 1024**3:.2f} GiB) into RAM", flush=True)
                    return _download_index(blob)
        except Exception as error:
            print(f"GCS index streaming unavailable ({error}); reading {index_path} via filesystem", flush=True)
    return faiss.read_index(index_path)


class DenseRetriever(BaseRetriever):
    def __init__(self, config):
        super().__init__(config)
        if config.faiss_gpu and faiss.get_num_gpus() < 1:
            raise RuntimeError("GPU FAISS requires a visible CUDA GPU; check CUDA_VISIBLE_DEVICES")
        self.index = _read_faiss_index(self.index_path, prefer_gcs_stream=not config.faiss_gpu)
        if config.faiss_gpu:
            self.index = _clone_faiss_index_to_gpu(self.index)
            print(f"FAISS device=gpu; visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')}; "
                  f"gpus={faiss.get_num_gpus()}; storage=float16; sharded=True; "
                  f"vectors={self.index.ntotal}; dimension={self.index.d}", flush=True)
        else:
            print(f"FAISS device=cpu; vectors={self.index.ntotal}; dimension={self.index.d}", flush=True)

        self.corpus = load_corpus(self.corpus_path)
        if len(self.corpus) != self.index.ntotal:
            raise ValueError("Corpus row count differs from FAISS index; copy the matched asset bundle")
        self.encoder = Encoder(
            model_name=self.retrieval_method,
            model_path=config.retrieval_model_path,
            pooling_method=config.retrieval_pooling_method,
            max_length=config.retrieval_query_max_length,
            use_fp16=config.retrieval_use_fp16,
        )
        self.topk = config.retrieval_topk
        self.batch_size = config.retrieval_batch_size

    def _search(self, query: str, num: int = None, return_score: bool = False):
        if num is None:
            num = self.topk
        query_emb = self.encoder.encode(query)
        scores, idxs = self.index.search(query_emb, k=num)
        idxs = idxs[0]
        scores = scores[0]
        results = load_docs(self.corpus, idxs)
        if return_score:
            return results, scores
        else:
            return results

    def _batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        if isinstance(query_list, str):
            query_list = [query_list]
        if num is None:
            num = self.topk

        results = []
        scores = []
        for start_idx in range(0, len(query_list), self.batch_size):
            query_batch = query_list[start_idx : start_idx + self.batch_size]
            batch_emb = self.encoder.encode(query_batch)
            batch_scores, batch_idxs = self.index.search(batch_emb, k=num)

            batch_scores = batch_scores.tolist()
            batch_idxs = batch_idxs.tolist()
            # load_docs is not vectorized, but is a python list approach
            flat_idxs = sum(batch_idxs, [])
            batch_results = load_docs(self.corpus, flat_idxs)
            # chunk them back
            batch_results = [batch_results[i * num : (i + 1) * num] for i in range(len(batch_idxs))]
            results.extend(batch_results)
            scores.extend(batch_scores)
        if return_score:
            return results, scores
        else:
            return results


def get_retriever(config):
    if config.retrieval_method == "bm25":
        return BM25Retriever(config)
    else:
        return DenseRetriever(config)


#####################################
# FastAPI server below
#####################################


class Config:
    """
    Minimal config class (simulating your argparse)
    Replace this with your real arguments or load them dynamically.
    """

    def __init__(
        self,
        retrieval_method: str = "bm25",
        retrieval_topk: int = 10,
        index_path: str = "./index/bm25",
        corpus_path: str = "./data/corpus.jsonl",
        dataset_path: str = "./data",
        data_split: str = "train",
        faiss_gpu: bool = True,
        retrieval_model_path: str = "./model",
        retrieval_pooling_method: str = "mean",
        retrieval_query_max_length: int = 256,
        retrieval_use_fp16: bool = False,
        retrieval_batch_size: int = 128,
    ):
        self.retrieval_method = retrieval_method
        self.retrieval_topk = retrieval_topk
        self.index_path = index_path
        self.corpus_path = corpus_path
        self.dataset_path = dataset_path
        self.data_split = data_split
        self.faiss_gpu = faiss_gpu
        self.retrieval_model_path = retrieval_model_path
        self.retrieval_pooling_method = retrieval_pooling_method
        self.retrieval_query_max_length = retrieval_query_max_length
        self.retrieval_use_fp16 = retrieval_use_fp16
        self.retrieval_batch_size = retrieval_batch_size


class QueryRequest(BaseModel):
    query: str
    topk: Optional[int] = None
    return_scores: bool = False


def create_app(config, retriever_factory=None):
    """Create and use shared E5/FAISS resources on one persistent worker thread,
    coalescing concurrent HTTP /retrieve requests into exact dynamic micro-batches."""
    factory = retriever_factory or get_retriever
    dev_str = "gpu" if config.faiss_gpu else "cpu"
    max_batch = max(1, int(os.environ.get("MOPD_RETRIEVER_MAX_BATCH", "256") or "256"))
    window_s = max(0.0, float(os.environ.get("MOPD_RETRIEVER_BATCH_WINDOW_MS", "15") or "15") / 1000.0)
    max_cache = max(0, int(os.environ.get("MOPD_RETRIEVER_CACHE_SIZE", "250000") or "250000"))

    retriever = None
    executor = None
    raw_cache = {}
    pending = []
    flusher_running = False

    def initialize():
        nonlocal retriever
        threads = int(os.environ.get("AGENTIC_OPD_RETRIEVER_THREADS", "8"))
        if threads < 1:
            raise ValueError("AGENTIC_OPD_RETRIEVER_THREADS must be positive")
        # OpenMP settings are local to the calling thread. GPU FAISS resources
        # must also be created and used by the same thread, not HTTP workers.
        faiss.omp_set_num_threads(threads)
        retriever = factory(config)
        print(f"Retriever worker ready; faiss_device={dev_str}; "
              f"concurrent_searches=1; microbatch_max={max_batch}; omp_threads={faiss.omp_get_max_threads()}", flush=True)

    def release():
        nonlocal retriever
        raw_cache.clear()
        retriever = None

    @asynccontextmanager
    async def lifespan(app):
        nonlocal executor
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="retriever")
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(executor, initialize)
            yield
        finally:
            try:
                await loop.run_in_executor(executor, release)
            finally:
                executor.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(lifespan=lifespan)

    def _format_resp(docs, scores, want_scores):
        if want_scores:
            payload = [{"document": doc, "score": float(score)} for doc, score in zip(docs, scores)]
        else:
            payload = docs
        return {"result": [payload], "faiss_device": dev_str}

    def _exec_batch_on_worker(queries, num_k):
        if hasattr(retriever, "batch_search") and len(queries) > 1:
            docs_list, scores_list = retriever.batch_search(queries, num=num_k, return_score=True)
            return list(zip(docs_list, [[float(x) for x in s] for s in scores_list]))
        out = []
        for q in queries:
            docs, scores = retriever.search(query=q, num=num_k, return_score=True)
            out.append((docs, [float(x) for x in scores]))
        return out

    def _exec_single_fallback(request):
        num = request.topk or config.retrieval_topk
        if request.return_scores:
            results, scores = retriever.search(query=request.query, num=num, return_score=True)
            results = [{"document": doc, "score": float(score)} for doc, score in zip(results, scores)]
        else:
            results = retriever.search(query=request.query, num=num, return_score=False)
        return {"result": [results], "faiss_device": dev_str}

    async def _flush_pending():
        nonlocal flusher_running
        loop = asyncio.get_running_loop()
        try:
            while pending:
                if window_s > 0 and hasattr(retriever, "batch_search"):
                    t0 = asyncio.get_running_loop().time()
                    while len(pending) < max_batch and (asyncio.get_running_loop().time() - t0) < window_s:
                        await asyncio.sleep(0.003)
                batch = pending[:max_batch]
                del pending[:max_batch]

                by_k = {}
                for item in batch:
                    by_k.setdefault(item[1], []).append(item)

                for num_k, items_k in by_k.items():
                    still_needed = []
                    for q_s, _, want_sc, fut in items_k:
                        c_hit = raw_cache.get((q_s, num_k)) if max_cache > 0 else None
                        if c_hit is not None:
                            if not fut.done():
                                fut.set_result(_format_resp(c_hit[0], c_hit[1], want_sc))
                        else:
                            still_needed.append((q_s, want_sc, fut))
                    if not still_needed:
                        continue
                    if not hasattr(retriever, "batch_search"):
                        for q_s, want_sc, fut in still_needed:
                            if fut.done():
                                continue
                            try:
                                req_obj = QueryRequest(query=q_s, topk=num_k, return_scores=want_sc)
                                res = await loop.run_in_executor(executor, _exec_single_fallback, req_obj)
                                fut.set_result(res)
                            except BaseException as exc:
                                fut.set_exception(exc)
                        continue

                    uniq_qs = list(dict.fromkeys(q_s for q_s, _, _ in still_needed))
                    try:
                        pairs = await loop.run_in_executor(executor, _exec_batch_on_worker, uniq_qs, num_k)
                        res_map = {}
                        for q_u, (docs_u, scores_u) in zip(uniq_qs, pairs):
                            res_map[q_u] = (docs_u, scores_u)
                            if len(raw_cache) < max_cache:
                                raw_cache[(q_u, num_k)] = (docs_u, scores_u)
                        for q_s, want_sc, fut in still_needed:
                            if not fut.done():
                                d_u, s_u = res_map[q_s]
                                fut.set_result(_format_resp(d_u, s_u, want_sc))
                    except BaseException as exc:
                        for _, _, fut in still_needed:
                            if not fut.done():
                                fut.set_exception(exc)
        finally:
            flusher_running = False
            if pending:
                flusher_running = True
                asyncio.create_task(_flush_pending())

    @app.post("/retrieve")
    async def retrieve_endpoint(request: QueryRequest):
        nonlocal flusher_running
        num_k = int(request.topk or config.retrieval_topk)
        want_sc = bool(request.return_scores)
        if max_cache > 0 and hasattr(retriever, "batch_search"):
            cached = raw_cache.get((request.query, num_k))
            if cached is not None:
                return _format_resp(cached[0], cached[1], want_sc)
        if max_batch <= 1 or not hasattr(retriever, "batch_search"):
            return await asyncio.get_running_loop().run_in_executor(executor, _exec_single_fallback, request)
        fut = asyncio.get_running_loop().create_future()
        pending.append((request.query, num_k, want_sc, fut))
        if not flusher_running:
            flusher_running = True
            asyncio.create_task(_flush_pending())
        return await fut

    return app


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Launch the local faiss retriever.")
    parser.add_argument(
        "--index_path", type=str, default="~/data/searchR1/e5_Flat.index", help="Corpus indexing file."
    )
    parser.add_argument(
        "--corpus_path",
        type=str,
        default="~/data/searchR1/corpus_arrow",
        help="Local corpus file.",
    )
    parser.add_argument("--topk", type=int, default=3, help="Number of retrieved passages for one query.")
    parser.add_argument("--retriever_name", type=str, default="e5", help="Name of the retriever model.")
    parser.add_argument(
        "--retriever_model", type=str, default="intfloat/e5-base-v2", help="Path of the retriever model."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--faiss_gpu", dest="faiss_gpu", action="store_true", help="Use GPU FAISS (default)")
    mode.add_argument("--faiss_cpu", dest="faiss_gpu", action="store_false", help="Use CPU FAISS explicitly")
    parser.set_defaults(faiss_gpu=True)
    parser.add_argument("--port", type=int, default=8000, help="Port to run the FastAPI server on.")

    args = parser.parse_args()

    # 1) Build a config (could also parse from arguments).
    #    In real usage, you'd parse your CLI arguments or environment variables.
    config = Config(
        retrieval_method=args.retriever_name,  # or "dense"
        index_path=args.index_path,
        corpus_path=args.corpus_path,
        retrieval_topk=args.topk,
        faiss_gpu=args.faiss_gpu,
        retrieval_model_path=args.retriever_model,
        retrieval_pooling_method="mean",
        retrieval_query_max_length=256,
        retrieval_use_fp16=True,
        retrieval_batch_size=512,  # this is unused in the current retrieval implementation, which only supports single query
    )

    # Load once in the service lifespan, on the thread that performs searches.
    uvicorn.run(create_app(config), host="0.0.0.0", port=args.port)

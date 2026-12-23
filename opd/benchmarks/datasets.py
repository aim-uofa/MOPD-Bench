"""Pinned, auditable datasets for single-turn MOPD and evaluation.

Original records are retained in ``reference_json``. A split named ``train``
in an evaluation-only release (AIME/IFEval/IFBench) is never a training pool.
"""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from .catalog import DAPO_URL, ACECODE_URL

# These are immutable HF revisions, rather than the moving default branch.
SOURCES = {
    "instruction_following": ("allenai/IF_multi_constraints_upto5", "2e3a77407b7fce69f95b248d64a884e3ae1c2423", ["data/train-00000-of-00001.parquet"], 95373),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", ["main/test-00000-of-00001.parquet"], 1319),
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", ["test.jsonl"], 500),
    "aime24": ("HuggingFaceH4/aime_2024", "2fe88a2f1091d5048c0f36abc874fb997b3dd99a", ["data/train-00000-of-00001.parquet"], 30),
    "aime25": ("math-ai/aime25", "563bb8404243c5f09de6ec262f2db674fe5bce9b", ["test.jsonl"], 30),
    "hmmt25": ("MathArena/hmmt_feb_2025", "6fdc4277120810ff75aa22d2d5489b91f7a262a1", ["data/train-00000-of-00001.parquet"], 30),
    "ifeval": ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", ["ifeval_input_data.jsonl"], 541),
    "ifbench": ("allenai/IFBench_test", "ed7c12452594b7028b15807b86d3938150b663ae", ["data/train-00000-of-00001.parquet"], 300),
}
LCB_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, path, *, session=None, expected_sha256=None):
    """Atomic download, retaining provenance; an interrupted file is never used."""
    import requests

    path = Path(path)
    client = session or requests
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size:
        if expected_sha256 is not None and sha256(path) != expected_sha256:
            raise ValueError(f"Source checksum mismatch: {path}")
        if path.suffix != ".parquet":
            return path
        import pyarrow.parquet as pq
        try:
            pq.read_metadata(path)
            return path
        except Exception:
            path.rename(path.with_suffix(f".invalid.{time.time_ns()}"))
    if os.environ.get("AGENTIC_OPD_OFFLINE") == "1":
        raise FileNotFoundError(f"Offline asset missing: {path}; copy the complete data/ bundle")
    temporary = path.with_suffix(path.suffix + ".part")
    for attempt in range(8):
        try:
            offset = temporary.stat().st_size if temporary.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with client.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
                if response.status_code == 416 and response.headers.get("Content-Range") == f"bytes */{offset}":
                    # A complete body was received before the previous attempt
                    # lost its connection. Validate it below before promotion.
                    complete_body = True
                else:
                    complete_body = False
                    response.raise_for_status()
                if not complete_body:
                    append = response.status_code == 206
                    if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise requests.ConnectionError(f"Invalid resumed range: {url}")
                    if not append:
                        offset = 0
                    with temporary.open("ab" if append else "wb") as stream:
                        for chunk in response.iter_content(1024**2):
                            stream.write(chunk)
                    length = response.headers.get("Content-Length")
                    if length and not response.headers.get("Content-Encoding") and temporary.stat().st_size - offset != int(length):
                        raise requests.ConnectionError(f"Incomplete download: {url}")
                    content_range = response.headers.get("Content-Range", "")
                    if append and content_range.rsplit("/", 1)[-1].isdigit() and temporary.stat().st_size != int(content_range.rsplit("/", 1)[-1]):
                        raise requests.ConnectionError(f"Incomplete resumed download: {url}")
            if path.suffix == ".parquet":
                import pyarrow.parquet as pq
                try:
                    pq.read_metadata(temporary)
                except Exception as error:
                    raise requests.ConnectionError(f"Incomplete parquet: {url}") from error
            if expected_sha256 is not None and sha256(temporary) != expected_sha256:
                raise ValueError(f"Downloaded source checksum mismatch: {path}")
            temporary.replace(path)
            return path
        except requests.RequestException:
            if attempt == 7:
                raise
            time.sleep(min(10, attempt + 1))


@contextmanager
def atomic_output(path):
    """Stage a complete asset in a private sibling file, including on shared host storage."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_records(path):
    return list(iter_records(path))


def iter_records(path):
    """Stream large LCB test suites instead of retaining several full copies."""
    if str(path).endswith(".parquet"):
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
            yield from batch.to_pylist()
    else:
        with Path(path).open() as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def data_path(root, name, *, train=False):
    return Path(root) / "data/mopd" / ("train" if train else "eval") / f"{name}.parquet"


def lcb_prompt(row):
    # Official generic chat template, without importing its optional API clients.
    system = "You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests."
    prompt = f"### Question:\n{row['question_content']}\n\n"
    if row.get("starter_code"):
        prompt += "### Format: You will use the following starter code to write the solution to the problem and enclose your code within delimiters.\n"
        prompt += f"```python\n{row['starter_code']}\n```\n\n"
    else:
        prompt += "### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n```python\n# YOUR CODE HERE\n```\n\n"
    prompt += "### Answer: (use the provided format with backticks)\n\n"
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


def normalize(name, row, index, *, train):
    if train:
        messages = row["prompt"] if name == "math" else row["context_messages"] if name == "code" else row["messages"]
        # Source IDs are not unique in ACECode hard. Preserve every original
        # row and its original ID, rather than silently deduplicating the pool.
        # DAPO's existing prepared pool uses its row number as task identity.
        # Keep that identity stable when rebuilding it from the pinned source.
        task_id = index if name == "math" else f"{index}:{row.get('id', row.get('key', index))}"
    elif name in {"ifeval", "ifbench"}:
        messages = [{"role": "user", "content": row["prompt"]}]
        task_id = row.get("key", index)
    elif name.startswith("livecodebench_"):
        messages = lcb_prompt(row)
        task_id = f"{row['platform']}/{row['question_id']}"
    elif name in {"humaneval_plus", "mbpp_plus"}:
        messages = [{"role": "user", "content": "Write a complete Python solution to the following task. Return the complete function, with any imports, in a Python code block.\n\n" + row["prompt"]}]
        task_id = row["task_id"]
    else:
        problem = row.get("question", row.get("problem"))
        if not problem:
            raise ValueError(f"No problem in {name} row {index}")
        messages = [{"role": "user", "content": problem + "\nPlease reason step by step, and put your final answer within \\boxed{}."}]
        task_id = row.get("unique_id", row.get("id", row.get("problem_idx", index)))
    if not messages or any(message["role"] == "assistant" for message in messages):
        raise ValueError(f"Expected a prompt without a gold assistant answer: {name}/{task_id}")
    return {"task_id": str(task_id), "messages_json": json.dumps(messages, ensure_ascii=False),
            "reference_json": json.dumps(row, ensure_ascii=False), "data_source": name}


def prepare_dataset(root, name, *, train=False):
    """Return a normalized full pool, with checksums, source revision and count."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    output = data_path(root, name, train=train)
    manifest_path = output.with_suffix(".manifest.json")
    if output.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest["sha256"] != sha256(output):
            raise ValueError(f"Prepared data checksum mismatch: {output}")
        return output
    if train and name not in {"math", "code", "instruction_following"}:
        raise ValueError("Agent environments use their own full training pools")
    source_files, sources, expected = [], [], None
    if train and name == "math":
        source_files = [download(DAPO_URL, root / "data/raw/math/dapo-math-17k-processed.parquet")]
        sources = [{"url": DAPO_URL}]
        expected = 17917
    elif train and name == "code":
        path = root / "data/raw/code/acecode_hard.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            if os.environ.get("AGENTIC_OPD_OFFLINE") == "1":
                raise FileNotFoundError(f"Offline asset missing: {path}; copy the complete data/ bundle")
            temporary = path.with_suffix(".jsonl.part")
            try:
                subprocess.run([sys.executable, "-m", "gdown", ACECODE_URL, "-O", str(temporary)], check=True)
            except subprocess.CalledProcessError as error:
                raise RuntimeError(f"ACECode download failed. Place the requested Drive file at {path}") from error
            temporary.replace(path)
        source_files = [path]
        sources = [{"url": ACECODE_URL}]
        expected = 20822
    elif name in {"humaneval_plus", "mbpp_plus"} and not train:
        from evalplus.data.humaneval import _ready_human_eval_plus_path, HUMANEVAL_PLUS_VERSION
        from evalplus.data.mbpp import _ready_mbpp_plus_path, MBPP_PLUS_VERSION
        getter = _ready_human_eval_plus_path if name == "humaneval_plus" else _ready_mbpp_plus_path
        # Keep the original JSON representation. MBPP's runtime loader converts
        # inputs to Python complex/tuple/set types; the grader loads those itself.
        source_files = [Path(getter())]
        sources = [{"repository": "https://github.com/evalplus/evalplus", "package_version": "0.3.1",
                    "release": HUMANEVAL_PLUS_VERSION if name == "humaneval_plus" else MBPP_PLUS_VERSION,
                    "mini": False, "noextreme": False}]
        expected = 164 if name == "humaneval_plus" else 378
    else:
        if name.startswith("livecodebench_"):
            version = int(name.rsplit("v", 1)[1])
            if version not in {5, 6}:
                raise ValueError("Supported cumulative LCB releases are v5 and v6")
            repo, revision = "livecodebench/code_generation_lite", LCB_REVISION
            files = ["test.jsonl"] + [f"test{i}.jsonl" for i in range(2, version + 1)]
            expected = 880 if version == 5 else 1055
        else:
            repo, revision, files, expected = SOURCES[name]
        for filename in files:
            url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}"
            source_files.append(download(url, root / "data/raw/hf" / repo / revision / filename))
            sources.append({"repository": repo, "revision": revision, "file": filename, "url": url})
    for source, path in zip(sources, source_files):
        # Provenance travels with the bundle; no source-machine absolute paths.
        source.update(local_path=Path(os.path.relpath(path, root)).as_posix(), sha256=sha256(path))
    output.parent.mkdir(parents=True, exist_ok=True)
    count, task_ids, batch = 0, set(), []
    schema = pa.schema([(field, pa.string()) for field in ("task_id", "messages_json", "reference_json", "data_source")])
    with atomic_output(output) as temporary:
        with pq.ParquetWriter(temporary, schema) as writer:
            for path in source_files:
                for row in iter_records(path):
                    normalized = normalize(name, row, count, train=train)
                    if normalized["task_id"] in task_ids:
                        raise ValueError(f"Duplicate task IDs in {name}")
                    task_ids.add(normalized["task_id"])
                    batch.append(normalized)
                    count += 1
                    if len(batch) >= 16:
                        writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                        batch.clear()
            if batch:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
        if expected is not None and count != expected:
            raise ValueError(f"{name}: expected complete pool of {expected}, received {count}")
    manifest = {"name": name, "purpose": "training" if train else "evaluation", "rows": count,
                "sources": sources, "sha256": sha256(output), "normalization_version": 1}
    with atomic_output(manifest_path) as temporary:
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {name}: {count} {'training' if train else 'evaluation'} tasks -> {output}", flush=True)
    return output

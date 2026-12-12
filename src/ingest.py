# BAAI/bge-small-en-v1.5 at 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a provides 512-token English retrieval embeddings on CPU.
import json
import re
import shutil
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CAP = "https://static.case.law/tc/1"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MODEL = f"https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/{REVISION}"
MODEL_DIR = ROOT / "data" / "model" / REVISION
DATABASE = "http://127.0.0.1:6333"
COLLECTION = "/collections/groundtruth_tax_v1"
CASE_COUNT = 150
TOKEN_LIMIT = 480
DIMENSIONS = 384
BATCH_SIZE = 16
WORKERS = 4
TIMEOUT = 120
ATTEMPTS = 4
SECTION = re.compile(r"(?:findings? of fact|opinion|conclusion(?:s of law)?|decision)[.:]?", re.I)


def _download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    for attempt in range(ATTEMPTS):
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
        try:
            request = Request(url, headers={"User-Agent": "Mozilla/5.0 Groundtruth/1.0"})
            with urlopen(request, timeout=TIMEOUT) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
                length = response.headers.get("Content-Length")
                if length and output.tell() != int(length):
                    raise OSError(f"Incomplete download from {url}")
            temporary.replace(path)
            return
        except (URLError, OSError):
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(2 ** attempt)
        finally:
            temporary.unlink(missing_ok=True)


def _case(entry: dict[str, Any]) -> Path:
    opinion_id = f"cap-{entry['id']}"
    path = RAW / f"{opinion_id}.json"
    if path.exists():
        return path
    url = f"{CAP}/cases/{entry['file_name']}.json"
    with tempfile.TemporaryDirectory(dir=RAW) as directory:
        staged = Path(directory) / path.name
        _download(url, staged)
        record = json.loads(staged.read_bytes())
        if record["id"] != entry["id"] or not record["casebody"]["opinions"]:
            raise ValueError(f"Unexpected CAP record at {url}")
        record.update(opinion_id=opinion_id, source_url=url)
        staged.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        staged.replace(path)
    return path


def _corpus() -> list[Path]:
    index = ROOT / "data" / "cap" / "tc-1.json"
    _download(f"{CAP}/CasesMetadata.json", index)
    entries = [
        case for case in json.loads(index.read_bytes())
        if case["court"]["name"] == "United States Tax Court"
        and case["jurisdiction"]["name"] == "U.S."
        and "commissioner" in case["name_abbreviation"].lower()
    ]
    entries.sort(key=lambda case: (case["first_page_order"], case["id"]))
    selected = entries[:CASE_COUNT]
    if len({case["id"] for case in selected}) != CASE_COUNT:
        raise ValueError("Volume did not supply 150 distinct Tax Court disputes")
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return list(pool.map(_case, selected))


def _passages(paragraphs: list[str], tokenizer: Tokenizer) -> Iterator[str]:
    pending = []
    size = 0
    for paragraph in paragraphs:
        offsets = tokenizer.encode(paragraph, add_special_tokens=False).offsets
        for start in range(0, len(offsets), TOKEN_LIMIT):
            end = min(start + TOKEN_LIMIT, len(offsets))
            part_size = end - start
            if size + part_size > TOKEN_LIMIT:
                yield "\n".join(pending)
                pending = []
                size = 0
            left = offsets[start][0] if start else 0
            right = offsets[end][0] if end < len(offsets) else len(paragraph)
            pending.append(paragraph[left:right].strip())
            size += part_size
    if pending:
        yield "\n".join(pending)


def _chunks(record: dict[str, Any], tokenizer: Tokenizer) -> Iterator[dict[str, Any]]:
    case_id = record["opinion_id"]
    for part, opinion in enumerate(record["casebody"]["opinions"], 1):
        sections: list[tuple[str, list[str]]] = [(opinion["type"], [])]
        for line in opinion["text"].splitlines():
            paragraph = line.strip()
            if SECTION.fullmatch(paragraph):
                sections.append((paragraph, []))
            elif paragraph:
                sections[-1][1].append(paragraph)
        for section, (heading, paragraphs) in enumerate(sections, 1):
            for number, text in enumerate(_passages(paragraphs, tokenizer), 1):
                yield {
                    "chunk_id": f"{case_id}-{part}-{section}-{number}",
                    "opinion_id": case_id,
                    "heading_path": [case_id, f"{part}. {opinion['type']}", heading],
                    "case_name": record["name_abbreviation"],
                    "source_url": record["source_url"],
                    "text": text,
                }


def _request(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    data = None if body is None else json.dumps(body).encode()
    request = Request(DATABASE + path, method=method, data=data,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=TIMEOUT) as response:
        return json.load(response)["result"]


def _store(batch: list[dict[str, Any]], session: ort.InferenceSession, tokenizer: Tokenizer) -> None:
    ids = {chunk["chunk_id"]: str(uuid.uuid5(uuid.NAMESPACE_URL, chunk["chunk_id"])) for chunk in batch}
    existing = _request("POST", COLLECTION + "/points", {
        "ids": list(ids.values()), "with_payload": True, "with_vector": False
    })
    saved = {point["id"]: point["payload"] for point in existing}
    batch = [chunk for chunk in batch if saved.get(ids[chunk["chunk_id"]]) != chunk]
    if not batch:
        return
    encoded = tokenizer.encode_batch([chunk["text"] for chunk in batch])
    arrays = {
        "input_ids": [item.ids for item in encoded],
        "attention_mask": [item.attention_mask for item in encoded],
        "token_type_ids": [item.type_ids for item in encoded],
    }
    inputs = {arg.name: np.asarray(arrays[arg.name], dtype=np.int64) for arg in session.get_inputs()}
    vectors = session.run(None, inputs)[0][:, 0, :]
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    points = []
    for chunk, vector in zip(batch, vectors, strict=True):
        points.append(dict(id=ids[chunk["chunk_id"]], vector=vector.tolist(), payload=chunk))
    _request("PUT", COLLECTION + "/points?wait=true", {"points": points})


def ingest_corpus() -> None:
    files = _corpus()
    _download(f"{MODEL}/tokenizer.json", MODEL_DIR / "tokenizer.json")
    _download(f"{MODEL}/onnx/model.onnx", MODEL_DIR / "model.onnx")
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    encoder = Tokenizer.from_str(tokenizer.to_str())
    encoder.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = WORKERS
    session = ort.InferenceSession(str(MODEL_DIR / "model.onnx"), options, providers=["CPUExecutionProvider"])
    try:
        _request("GET", COLLECTION)
    except HTTPError as error:
        if error.code != 404:
            raise
        try:
            _request("PUT", COLLECTION, {"vectors": {"size": DIMENSIONS, "distance": "Cosine"}})
        except HTTPError as conflict:
            if conflict.code != 409:
                raise
    batch = []
    total = 0
    for path in files:
        chunks = list(_chunks(json.loads(path.read_bytes()), tokenizer))
        if not chunks:
            raise ValueError(f"No opinion text in {path}")
        total += len(chunks)
        for chunk in chunks:
            batch.append(chunk)
            if len(batch) == BATCH_SIZE:
                _store(batch, session, encoder)
                batch.clear()
    if batch:
        _store(batch, session, encoder)
    actual = _request("POST", COLLECTION + "/points/count", {"exact": True})["count"]
    if actual != total:
        raise ValueError(f"Expected {total} chunks in Qdrant, found {actual}")
    print(f"Verified {len(files)} opinions and {actual} Qdrant points.")


if __name__ == "__main__":
    ingest_corpus()

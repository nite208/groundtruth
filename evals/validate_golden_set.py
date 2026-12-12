import argparse
import json
from pathlib import Path

GOLDEN_SET = Path(__file__).resolve().parent / "data" / "golden_set.jsonl"
FIELDS = {"id", "question", "gold_chunk_ids", "answerable"}
SINGLE_END = 60
DOUBLE_END = 80
PARAPHRASE_END = 90
QUESTION_COUNT = 100


def validate(path: Path) -> set[str]:
    expected = {f"q-{number:03}" for number in range(1, QUESTION_COUNT + 1)}
    seen: set[str] = set()
    gold: set[str] = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Line {line_number}: {error.msg}") from error
            if not isinstance(row, dict) or row.keys() != FIELDS:
                raise ValueError(f"Line {line_number}: unexpected fields")
            identifier = row["id"]
            if not isinstance(identifier, str) or identifier not in expected:
                raise ValueError(f"Line {line_number}: invalid id")
            if identifier in seen:
                raise ValueError(f"Line {line_number}: duplicate {identifier}")
            seen.add(identifier)
            if not isinstance(row["question"], str) or not row["question"].strip():
                raise ValueError(f"{identifier}: empty or invalid question")
            number = int(identifier[2:])
            answerable = number <= PARAPHRASE_END
            count = 1 if answerable else 0
            if SINGLE_END < number <= DOUBLE_END:
                count = 2
            ids = row["gold_chunk_ids"]
            if row["answerable"] is not answerable:
                raise ValueError(f"{identifier}: unexpected answerability")
            if not isinstance(ids, list) or len(ids) != count:
                raise ValueError(f"{identifier}: expected {count} gold chunk IDs")
            if not all(isinstance(item, str) and item.strip() for item in ids):
                raise ValueError(f"{identifier}: invalid gold chunk ID")
            if len(set(ids)) != count:
                raise ValueError(f"{identifier}: repeated gold chunk ID")
            gold.update(ids)
    if seen != expected:
        raise ValueError(f"Missing IDs: {sorted(expected - seen)}")
    print(f"Validated {len(seen)} JSONL records with unique IDs.")
    return gold


def _check_store(ids: set[str]) -> None:
    from src.ingest import COLLECTION, _request

    result = _request("POST", COLLECTION + "/points/scroll", {
        "filter": {"must": [{"key": "chunk_id", "match": {"any": sorted(ids)}}]},
        "limit": len(ids) + 1,
        "with_payload": ["chunk_id"],
        "with_vector": False,
    })
    found = {point["payload"]["chunk_id"] for point in result["points"]}
    if found != ids or len(result["points"]) != len(ids):
        raise ValueError(f"Gold reference mismatch in Qdrant. Missing: {sorted(ids - found)}")
    print(f"Resolved all {len(ids)} distinct gold chunk IDs in Qdrant.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-store", action="store_true")
    arguments = parser.parse_args()
    gold_ids = validate(GOLDEN_SET)
    if arguments.check_store:
        _check_store(gold_ids)

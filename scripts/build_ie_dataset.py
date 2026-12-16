"""Build structured information extraction (IE) SFT/val/test datasets from train.json."""

from __future__ import annotations

import json
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRIVATE_DIR = PROJECT_ROOT / "data" / "private"
INPUT_PATH = PRIVATE_DIR / "train.json"

IE_INSTRUCTION = (
    "请从以下汽车故障文本中抽取所有故障三元组（头实体、关系、尾实体），"
    "以标准 JSON 数组输出，每个元素包含 head、relation、tail 三个字段。"
)


def convert_record(raw: dict) -> tuple[str, dict]:
    """Convert one raw JSONL record into an Alpaca IE sample."""
    rec_id = str(raw.get("ID", "")).strip()
    text = str(raw.get("text", "")).strip()
    seen: set[tuple[str, str, str]] = set()
    triples: list[dict[str, str]] = []
    for spo in raw.get("spo_list", []):
        head = str((spo.get("h") or {}).get("name", "")).strip()
        tail = str((spo.get("t") or {}).get("name", "")).strip()
        relation = str(spo.get("relation", "部件故障")).strip() or "部件故障"
        if not head or not tail:
            continue
        key = (head, relation, tail)
        if key in seen:
            continue
        seen.add(key)
        triples.append({"head": head, "relation": relation, "tail": tail})

    sample = {
        "instruction": IE_INSTRUCTION,
        "input": text,
        "output": json.dumps(triples, ensure_ascii=False),
    }
    return rec_id, sample


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing input file: {INPUT_PATH}")

    records: list[tuple[str, dict]] = []
    with INPUT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            records.append(convert_record(raw))

    rng = random.Random(42)
    indices = list(range(len(records)))
    rng.shuffle(indices)

    total = len(indices)
    n_train = int(round(total * 0.85))
    n_val = int(round(total * 0.05))
    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    train_samples = [records[i][1] for i in train_idx]
    val_samples = [records[i][1] for i in val_idx]
    test_samples = [records[i][1] for i in test_idx]

    split_ids = {
        "train_ids": [records[i][0] for i in train_idx],
        "val_ids": [records[i][0] for i in val_idx],
        "test_ids": [records[i][0] for i in test_idx],
    }

    (PRIVATE_DIR / "ie_train.json").write_text(
        json.dumps(train_samples, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (PRIVATE_DIR / "ie_val.json").write_text(
        json.dumps(val_samples, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (PRIVATE_DIR / "ie_test.json").write_text(
        json.dumps(test_samples, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (PRIVATE_DIR / "ie_split_ids.json").write_text(
        json.dumps(split_ids, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    dataset_info = {
        "ie_train": {
            "file_name": "ie_train.json",
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "response": "output",
            },
        },
        "ie_val": {
            "file_name": "ie_val.json",
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "response": "output",
            },
        },
        "agent_distill_train": {
            "file_name": "agent_distill_train.json",
            "formatting": "sharegpt",
            "columns": {
                "messages": "conversations",
                "system": "system",
                "tools": "tools",
            },
            "tags": {
                "role_tag": "from",
                "content_tag": "value",
                "user_tag": "human",
                "assistant_tag": "gpt",
                "observation_tag": "observation",
                "function_tag": "function_call",
            },
        },
    }
    (PRIVATE_DIR / "dataset_info.json").write_text(
        json.dumps(dataset_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Validate all outputs are valid JSON arrays
    for name, samples in [("ie_train", train_samples), ("ie_val", val_samples), ("ie_test", test_samples)]:
        for s in samples:
            parsed = json.loads(s["output"])
            assert isinstance(parsed, list), f"Invalid JSON output in {name}"

    print(
        f"IE dataset built: total={total}, "
        f"train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}"
    )


if __name__ == "__main__":
    main()

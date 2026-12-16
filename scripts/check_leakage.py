"""Verify zero data leakage between eval_set.json, ie_test.json, and training datasets."""

from __future__ import annotations

import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRIVATE_DIR = PROJECT_ROOT / "data" / "private"


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text.strip().lower())


def extract_eval_entities(eval_items: list[dict]) -> set[str]:
    """Extract primary target entities from eval_set.json questions & expected_entities."""
    entities: set[str] = set()
    for item in eval_items:
        for ent in item.get("expected_entities", []):
            ent = str(ent).strip()
            if len(ent) >= 2:
                entities.add(ent)
    return entities


def main() -> None:
    eval_path = PRIVATE_DIR / "eval_set.json"
    ie_train_path = PRIVATE_DIR / "ie_train.json"
    ie_test_path = PRIVATE_DIR / "ie_test.json"
    split_ids_path = PRIVATE_DIR / "ie_split_ids.json"
    distill_path = PRIVATE_DIR / "agent_distill_train.json"

    eval_items = json.loads(eval_path.read_text(encoding="utf-8"))
    eval_questions = {normalize(item["question"]) for item in eval_items}
    eval_entities = extract_eval_entities(eval_items)

    # 1. Check ie_train vs ie_test
    if split_ids_path.exists():
        split_ids = json.loads(split_ids_path.read_text(encoding="utf-8"))
        train_ids = set(split_ids["train_ids"])
        val_ids = set(split_ids["val_ids"])
        test_ids = set(split_ids["test_ids"])
        assert len(train_ids & test_ids) == 0, "ID overlap between ie_train and ie_test!"
        assert len(train_ids & val_ids) == 0, "ID overlap between ie_train and ie_val!"
        assert len(val_ids & test_ids) == 0, "ID overlap between ie_val and ie_test!"
        print(f"[PASS] IE split IDs disjoint: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")

    if ie_train_path.exists() and ie_test_path.exists():
        ie_train = json.loads(ie_train_path.read_text(encoding="utf-8"))
        ie_test = json.loads(ie_test_path.read_text(encoding="utf-8"))
        train_texts = {normalize(x["input"]) for x in ie_train}
        test_texts = {normalize(x["input"]) for x in ie_test}
        overlap = train_texts & test_texts
        assert len(overlap) == 0, f"Text overlap between ie_train and ie_test: {len(overlap)}"
        print(f"[PASS] IE train/test texts disjoint (0 overlap)")

    # 2. Check agent_distill_train & agent_distill_balanced vs eval_set
    for fname in ("agent_distill_train.json", "agent_distill_balanced.json"):
        p = PRIVATE_DIR / fname
        if not p.exists():
            print(f"[SKIP] {fname} not generated yet.")
            continue
        distill_items = json.loads(p.read_text(encoding="utf-8"))
        distill_questions = set()
        for item in distill_items:
            for msg in item.get("conversations", []):
                if msg.get("from") == "human":
                    distill_questions.add(normalize(msg["value"]))
                    break

        q_overlap = eval_questions & distill_questions
        assert len(q_overlap) == 0, f"Question overlap with eval_set in {fname}: {q_overlap}"

        for dq in distill_questions:
            for eq in eval_questions:
                if eq in dq or dq in eq:
                    raise AssertionError(f"Near-duplicate question in {fname}: {dq} vs {eq}")
        print(
            f"[PASS] {fname} ({len(distill_items)} samples) has 0 question overlap "
            f"with eval_set ({len(eval_items)} questions)."
        )


if __name__ == "__main__":
    main()

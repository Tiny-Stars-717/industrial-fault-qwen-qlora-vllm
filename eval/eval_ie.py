"""Evaluate structured triple extraction (IE) on data/private/ie_test.json."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from eval.mcp_harness import strip_think  # noqa: E402

IE_TEST_PATH = PROJECT_ROOT / "data" / "private" / "ie_test.json"
RESULTS_PATH = PROJECT_ROOT / "eval" / "results" / "ie_summary.json"


def parse_triples(raw_text: str) -> tuple[bool, set[tuple[str, str, str]]]:
    """Parse model output into a set of (head, relation, tail) triples."""
    cleaned = strip_think(raw_text)
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        # Try extracting first JSON array substring
        m = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
        if not m:
            return False, set()
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return False, set()

    if not isinstance(obj, list):
        return False, set()

    triples: set[tuple[str, str, str]] = set()
    for item in obj:
        if not isinstance(item, dict):
            return False, set()
        h = str(item.get("head", "")).strip()
        r = str(item.get("relation", "")).strip()
        t = str(item.get("tail", "")).strip()
        if h and r and t:
            triples.add((h, r, t))
    return True, triples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--is-vllm", action="store_true", default=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    label = args.label or args.model
    items = json.loads(IE_TEST_PATH.read_text(encoding="utf-8"))
    if args.limit > 0:
        items = items[: args.limit]

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    def _run_one(idx: int, item: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": args.model,
            "messages": [
                {"role": "user", "content": f"{item['instruction']}\n{item['input']}"},
            ],
            "temperature": 0.0,
            "max_tokens": 512,
        }
        if args.is_vllm:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.perf_counter()
        resp = client.chat.completions.create(**kwargs)
        lat = time.perf_counter() - t0
        raw_out = resp.choices[0].message.content or ""
        valid_json, pred = parse_triples(raw_out)
        gold_list = json.loads(item["output"])
        gold = {(g["head"].strip(), g["relation"].strip(), g["tail"].strip()) for g in gold_list}
        tp = len(pred & gold)
        return {
            "idx": idx,
            "valid_json": valid_json,
            "tp": tp,
            "pred_count": len(pred),
            "gold_count": len(gold),
            "latency_sec": lat,
        }

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_one, i, it) for i, it in enumerate(items)]
        for fut in as_completed(futs):
            rows.append(fut.result())

    total = len(rows)
    valid_cnt = sum(1 for r in rows if r["valid_json"])
    tp_sum = sum(r["tp"] for r in rows)
    pred_sum = sum(r["pred_count"] for r in rows)
    gold_sum = sum(r["gold_count"] for r in rows)

    precision = round(tp_sum / pred_sum, 4) if pred_sum else 0.0
    recall = round(tp_sum / gold_sum, 4) if gold_sum else 0.0
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) else 0.0
    json_rate = round(valid_cnt / total, 4) if total else 0.0
    avg_lat = round(sum(r["latency_sec"] for r in rows) / total, 3) if total else 0.0

    summary = {
        "model": args.model,
        "label": label,
        "total_samples": total,
        "json_valid_rate": json_rate,
        "precision": precision,
        "recall": recall,
        "micro_f1": f1,
        "avg_latency_sec": avg_lat,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if RESULTS_PATH.exists():
        existing = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    existing[label] = summary
    RESULTS_PATH.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Run 40-question 5-category E2E Agent evaluation using local mcp_harness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from eval.mcp_harness import EVAL_PATH, get_stores, run_agent_loop, score_case  # noqa: E402

SUMMARY_PATH = PROJECT_ROOT / "eval" / "results" / "agent_e2e_summary.json"
DETAILS_DIR = PROJECT_ROOT / "outputs" / "eval_details"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--is-vllm", action="store_true", default=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    label = args.label or args.model
    get_stores()  # Initialize graph + vector store once
    items = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    if args.limit > 0:
        items = items[: args.limit]

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)
    details: list[dict[str, Any]] = []

    for idx, item in enumerate(items, 1):
        resp = run_agent_loop(
            client=client,
            model=args.model,
            question=str(item["question"]),
            max_steps=6,
            is_vllm=args.is_vllm,
            temperature=0.1,
            max_tokens=768,
        )
        scored = score_case(item, resp)
        details.append(scored)
        print(
            f"[{idx}/{len(items)}] {scored['id']} ({scored['category']}) "
            f"passed={scored['passed']} tools={scored['tool_call_count']} lat={scored['latency_sec']}s"
        )

    answerable = [d for d in details if not d["should_refuse"]]
    refusal_items = [d for d in details if d["should_refuse"]]
    with_tools = [d for d in details if d["tool_call_count"] > 0 and d["tool_ok"]]

    cat_acc: dict[str, float] = {}
    for cat in sorted({str(d["category"]) for d in details}):
        rows = [d for d in details if d["category"] == cat]
        cat_acc[cat] = round(sum(d["passed"] for d in rows) / len(rows), 4)

    summary = {
        "model": args.model,
        "label": label,
        "total_cases": len(details),
        "overall_accuracy": round(sum(d["passed"] for d in details) / len(details), 4),
        "answer_accuracy": round(sum(d["passed"] for d in answerable) / len(answerable), 4) if answerable else 0.0,
        "refusal_accuracy": round(sum(d["passed"] for d in refusal_items) / len(refusal_items), 4) if refusal_items else 0.0,
        "tool_call_success_rate": round(len(with_tools) / len(details), 4) if details else 0.0,
        "avg_latency_sec": round(sum(d["latency_sec"] for d in details) / len(details), 3) if details else 0.0,
        "category_accuracy": cat_acc,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if SUMMARY_PATH.exists():
        existing = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    existing[label] = summary
    SUMMARY_PATH.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

    DETAILS_DIR.mkdir(parents=True, exist_ok=True)
    safe_label = label.replace("/", "_")
    (DETAILS_DIR / f"{safe_label}_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

"""Benchmark vLLM first output and end-to-end latency with Prefix Caching ON vs OFF."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


BENCH_PATH = PROJECT_ROOT / "eval" / "results" / "vllm_first_output.json"

BENCH_PROMPTS = [
    "发动机常见有哪些故障现象？",
    "火花塞常见有哪些故障现象？",
    "出现异响故障现象时，通常是哪些设备或部件出了问题？",
    "ABS控制单元常见有哪些故障现象？",
    "知识图谱是否记录过刹车片发生积碳的故障？",
    "变速箱漏油可能是什么原因？",
    "汽车水箱温度过高怎么排查？",
    "空调压缩机不工作有哪些故障现象？",
]


def measure_first_output_and_total(client: Any, model: str, question: str) -> tuple[float, float, int]:
    from eval.mcp_harness import OPENAI_TOOL_SCHEMAS, SYSTEM_PROMPT

    t0 = time.perf_counter()
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        tools=OPENAI_TOOL_SCHEMAS,
        temperature=0.1,
        max_tokens=128,
        stream=True,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return measure_stream(stream, t0)


def measure_stream(stream, t0):
    first = None
    chunks = 0
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        calls = (getattr(c, "function", None) for c in delta.tool_calls or [])
        if not delta.content and not any(
            f and (f.name or f.arguments) for f in calls
        ):
            continue
        if first is None:
            first = time.perf_counter() - t0
        chunks += 1
    if first is None:
        raise ValueError("Stream ended without text or tool output")
    return first, time.perf_counter() - t0, chunks


def percentile_ms(values, q):
    return round(sorted(values)[math.ceil(len(values) * q) - 1] * 1000, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", required=True, help="e.g. prefix_caching_on or prefix_caching_off")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    from openai import OpenAI

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    # Warmup 1 request (excluded from steady-state average, also recorded)
    w_first_output, w_total, _ = measure_first_output_and_total(client, args.model, "你好，请准备故障诊断。")

    first_outputs, totals = [], []
    for q in BENCH_PROMPTS * args.repeats:
        first_output, total, _ = measure_first_output_and_total(client, args.model, q)
        first_outputs.append(first_output)
        totals.append(total)

    result = {
        "model": args.model,
        "mode": args.mode,
        "warmup_first_output_ms": round(w_first_output * 1000, 1),
        "avg_first_output_ms": round(sum(first_outputs) / len(first_outputs) * 1000, 1),
        "avg_total_ms": round(sum(totals) / len(totals) * 1000, 1),
        "num_requests": len(first_outputs),
        "p50_first_output_ms": percentile_ms(first_outputs, 0.50),
        "p95_first_output_ms": percentile_ms(first_outputs, 0.95),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))

    BENCH_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if BENCH_PATH.exists():
        existing = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    existing[args.mode] = result
    BENCH_PATH.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

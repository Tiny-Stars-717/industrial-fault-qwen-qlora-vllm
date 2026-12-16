"""Benchmark vLLM TTFT and end-to-end latency with Prefix Caching ON vs OFF."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from eval.mcp_harness import OPENAI_TOOL_SCHEMAS, SYSTEM_PROMPT  # noqa: E402

BENCH_PATH = PROJECT_ROOT / "eval" / "results" / "vllm_bench.json"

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


def measure_ttft_and_total(client: OpenAI, model: str, question: str) -> tuple[float, float, int]:
    t0 = time.perf_counter()
    ttft = 0.0
    tokens = 0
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
    for chunk in stream:
        if ttft == 0.0:
            ttft = time.perf_counter() - t0
        if chunk.choices and (chunk.choices[0].delta.content or chunk.choices[0].delta.tool_calls):
            tokens += 1
    total = time.perf_counter() - t0
    return ttft, total, max(tokens, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", required=True, help="e.g. prefix_caching_on or prefix_caching_off")
    args = parser.parse_args()

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    # Warmup 1 request (excluded from steady-state average, also recorded)
    w_ttft, w_total, _ = measure_ttft_and_total(client, args.model, "你好，请准备故障诊断。")

    ttfts, totals = [], []
    for q in BENCH_PROMPTS:
        ttft, total, _ = measure_ttft_and_total(client, args.model, q)
        ttfts.append(ttft)
        totals.append(total)

    result = {
        "model": args.model,
        "mode": args.mode,
        "warmup_ttft_ms": round(w_ttft * 1000, 1),
        "avg_ttft_ms": round(sum(ttfts) / len(ttfts) * 1000, 1),
        "avg_total_ms": round(sum(totals) / len(totals) * 1000, 1),
        "num_requests": len(BENCH_PROMPTS),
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

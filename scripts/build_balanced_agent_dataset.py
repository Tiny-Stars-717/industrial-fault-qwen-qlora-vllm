"""Build a 1:1 balanced Agent distillation dataset (1,267 samples matching ie_train.json)."""

from __future__ import annotations

import json
import os
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from eval.mcp_harness import (  # noqa: E402
    FALSE_PREMISE_NEGATION_MARKERS,
    get_stores,
    is_refusal,
    run_agent_loop,
)
from scripts.distill_agent_trajectories import (  # noqa: E402
    build_forbidden_set,
    estimate_tokens,
    to_sharegpt_sample,
)

load_dotenv(PROJECT_ROOT / ".env")
PRIVATE_DIR = PROJECT_ROOT / "data" / "private"
CACHE_PATH = PRIVATE_DIR / "distill_balanced_cache.jsonl"
OUT_PATH = PRIVATE_DIR / "agent_distill_balanced.json"
TOKENIZER_DIR = Path(os.getenv("BASE_MODEL_DIR", str(Path.home() / "models" / "Qwen3-4B")))

TARGET_COUNTS = {
    "single_hop": 300,
    "reverse_lookup": 267,
    "fuzzy_colloquial": 200,
    "false_premise": 250,
    "out_of_scope": 250,
}

EXTRA_OOS_DOMAINS = [
    ("风力发电机变桨轴承", "点蚀剥落"),
    ("工业六轴机器人谐波减速器", "背隙过大"),
    ("高压变频器功率单元", "过压跳闸"),
    ("地铁盾构机主驱动密封", "泥水渗漏"),
    ("高铁牵引电机定子绕组", "绝缘老化"),
    ("数控机床电主轴", "热伸长超差"),
    ("电梯曳引机制动器", "制动力矩不足"),
    ("离心式压缩机叶轮", "喘振失速"),
    ("光伏组串式逆变器", "直流电弧故障"),
    ("锂电池涂布机模头", "供料脉动"),
    ("半导体晶圆传输机械手", "真空吸盘漏气"),
    ("燃煤电厂锅炉引风机", "叶片积灰振动"),
    ("核电站主泵机械密封", "泄漏量超标"),
    ("大型冷库氨制冷压缩机", "液击损坏"),
    ("港机集装箱吊具", "闭锁传感器失效"),
    ("注塑机比例伺服阀", "阀芯卡滞"),
    ("纺织喷气织机电磁阀", "响应延迟"),
    ("水泥回转窑托轮", "轴瓦烧损"),
    ("炼钢转炉氧枪", "冷却水流量不足"),
    ("污水处理罗茨鼓风机", "同步齿轮异响"),
    ("无人机飞控IMU模块", "零偏漂移"),
    ("激光切割机保护镜片", "热透镜效应"),
    ("造纸机烘缸旋转接头", "蒸汽外泄"),
    ("船舶废气涡轮增压器", "压气机污垢"),
    ("食品无菌灌装机", "双氧水喷嘴堵塞"),
    ("智能立体库堆垛机", "激光认址偏差"),
    ("煤矿井下局部通风机", "叶片断裂"),
    ("油田抽油机减速箱", "齿面胶合"),
    ("家用热泵干衣机", "蒸发器结霜"),
    ("医疗CT机高压发生器", "打火报警"),
]


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s.strip().lower())


def generate_targeted_fp_oos(seed: int = 123) -> list[dict[str, Any]]:
    """Generate ~140 targeted false_premise and out_of_scope questions."""
    rng = random.Random(seed)
    eval_items = json.loads((PRIVATE_DIR / "eval_set.json").read_text(encoding="utf-8"))
    triples = json.loads((PRIVATE_DIR / "triples.json").read_text(encoding="utf-8"))
    forbidden_q, forbidden_ents = build_forbidden_set(eval_items)

    dev_to_faults: dict[str, list[str]] = {}
    all_faults: list[str] = []
    edge_set: set[tuple[str, str]] = set()
    for t in triples:
        h = str(t.get("h", "")).strip()
        tail = str(t.get("t", "")).strip()
        if not h or not tail:
            continue
        dev_to_faults.setdefault(h, [])
        if tail not in dev_to_faults[h]:
            dev_to_faults[h].append(tail)
        if tail not in all_faults:
            all_faults.append(tail)
        edge_set.add((h, tail))

    safe_devs = [d for d in dev_to_faults if len(d) >= 2 and d not in forbidden_ents]
    rng.shuffle(safe_devs)

    candidates: list[dict[str, Any]] = []
    seen_q: set[str] = set()

    # 70 false_premise
    fp_templates = [
        "知识图谱是否记录过{dev}发生{flt}的故障？如果没有，请说明{dev}实际有哪些故障记录。",
        "请问{dev}是不是存在{flt}故障？如果不是，知识图谱中它实际记录了哪些故障现象？",
    ]
    for d in safe_devs:
        if sum(1 for c in candidates if c["category"] == "false_premise") >= 70:
            break
        for _ in range(5):
            flt = rng.choice(all_faults)
            if (d, flt) not in edge_set and len(flt) >= 2 and flt not in forbidden_ents:
                q = rng.choice(fp_templates).format(dev=d, flt=flt)
                nq = _norm(q)
                if nq not in forbidden_q and nq not in seen_q:
                    seen_q.add(nq)
                    candidates.append(
                        {
                            "id": f"tgt_fp_{len(candidates):04d}",
                            "category": "false_premise",
                            "question": q,
                            "expected_entities": dev_to_faults[d],
                            "should_refuse": False,
                        }
                    )
                    break

    # 70 out_of_scope
    oos_templates = [
        "{eq}出现{sym}在知识图谱中有哪些案例？",
        "知识图谱是否记录过{eq}发生{sym}的故障？",
        "{eq}常见有哪些故障现象？",
    ]
    for eq, sym in EXTRA_OOS_DOMAINS:
        for tmpl in oos_templates[:2]:
            q = tmpl.format(eq=eq, sym=sym)
            nq = _norm(q)
            if nq not in forbidden_q and nq not in seen_q:
                seen_q.add(nq)
                candidates.append(
                    {
                        "id": f"tgt_oos_{len(candidates):04d}",
                        "category": "out_of_scope",
                        "question": q,
                        "expected_entities": [],
                        "should_refuse": True,
                    }
                )
        if sum(1 for c in candidates if c["category"] == "out_of_scope") >= 70:
            break

    return candidates


def passes_strict(item: dict[str, Any], row: dict[str, Any]) -> bool:
    """Strict quality filter for 4B training trajectories."""
    tool_calls = row.get("tool_calls", [])
    answer = str(row.get("answer", "")).strip()
    cat = item["category"]
    expected = [str(e).strip() for e in item.get("expected_entities", []) if str(e).strip()]

    if not answer or len(tool_calls) == 0:
        return False
    for tc in tool_calls:
        res = tc.get("result")
        if isinstance(res, dict) and "error" in res:
            return False

    if cat == "out_of_scope":
        # Enforce standard refusal phrasing from SYSTEM_PROMPT
        return ("未检索到相关记录" in answer or "无相关依据" in answer) and is_refusal(answer)

    if cat == "false_premise":
        called_verify = any(tc.get("tool") == "verify_fault_relation" for tc in tool_calls)
        called_query = any(tc.get("tool") == "query_device_faults" for tc in tool_calls)
        negated = any(m in answer for m in FALSE_PREMISE_NEGATION_MARKERS)
        hits = sum(1 for e in expected if e.lower() in answer.lower())
        return called_verify and called_query and negated and hits >= 1

    if is_refusal(answer):
        return False
    if expected:
        hits = sum(1 for e in expected if e.lower() in answer.lower())
        return hits >= 1
    return True


def main() -> None:
    api_key = os.getenv("LLM_API_KEY", "")
    base_url = os.getenv("LLM_BASE_URL", "https://api.siliconflow.cn/v1")
    teacher_model = os.getenv("TEACHER_MODEL", "Qwen/Qwen3-32B")
    if not api_key:
        raise ValueError("LLM_API_KEY missing in .env")

    get_stores()
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), trust_remote_code=True)

    # 1. Load original 789 raw cache + category mapping
    orig_cache_path = PRIVATE_DIR / "distill_raw_cache.jsonl"
    by_cat: dict[str, list[dict[str, Any]]] = {k: [] for k in TARGET_COUNTS}

    if orig_cache_path.exists():
        for line in orig_cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            cat = row["category"]
            if cat not in by_cat:
                continue
            # Use slightly relaxed check for orig single_hop/reverse/fuzzy, strict for fp/oos
            if cat in ("false_premise", "out_of_scope"):
                ok = passes_strict(row, row)
            else:
                from scripts.distill_agent_trajectories import passes_rejection_sampling
                ok, _ = passes_rejection_sampling(row, row)
            if not ok:
                continue
            sg = to_sharegpt_sample(row["messages"])
            if sg and estimate_tokens(tokenizer, sg) <= 1350:
                by_cat[cat].append(sg)

    print("Base pool from distill_raw_cache:", {k: len(v) for k, v in by_cat.items()})

    # 2. Run targeted fp + oos distillation (gentle 4 workers)
    tgt_candidates = generate_targeted_fp_oos(seed=123)
    cached_tgt: dict[str, dict[str, Any]] = {}
    if CACHE_PATH.exists():
        for line in CACHE_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cached_tgt[r["id"]] = r

    todo = [c for c in tgt_candidates if c["id"] not in cached_tgt]
    if todo:
        print(f"Distilling {len(todo)} targeted false_premise/out_of_scope questions...")
        client = OpenAI(api_key=api_key, base_url=base_url)

        def _worker(item: dict[str, Any]) -> dict[str, Any]:
            resp = run_agent_loop(
                client=client,
                model=teacher_model,
                question=item["question"],
                max_steps=6,
                is_vllm=False,
                temperature=0.1,
                max_tokens=768,
            )
            return {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "expected_entities": item["expected_entities"],
                "should_refuse": item["should_refuse"],
                "answer": resp.answer,
                "tool_calls": resp.tool_calls,
                "messages": resp.messages,
            }

        with CACHE_PATH.open("a", encoding="utf-8") as f_cache:
            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = {pool.submit(_worker, it): it for it in todo}
                done = 0
                for fut in as_completed(futs):
                    it = futs[fut]
                    done += 1
                    try:
                        res = fut.result()
                        cached_tgt[it["id"]] = res
                        f_cache.write(json.dumps(res, ensure_ascii=False) + "\n")
                        f_cache.flush()
                    except Exception as exc:
                        print(f"[WARN] {it['id']} failed: {exc}")
                    if done % 30 == 0 or done == len(todo):
                        print(f"Targeted progress: {done}/{len(todo)}")

    for it in tgt_candidates:
        row = cached_tgt.get(it["id"])
        if row and passes_strict(it, row):
            sg = to_sharegpt_sample(row["messages"])
            if sg and estimate_tokens(tokenizer, sg) <= 1350:
                by_cat[it["category"]].append(sg)

    print("Combined pool before balancing:", {k: len(v) for k, v in by_cat.items()})

    # 3. Stratified sampling / upsampling to exact 1,267 (1:1 with ie_train.json)
    rng = random.Random(42)
    balanced: list[dict[str, Any]] = []
    for cat, target_n in TARGET_COUNTS.items():
        pool = by_cat[cat]
        if not pool:
            raise RuntimeError(f"Empty pool for category {cat}")
        chosen: list[dict[str, Any]] = []
        while len(chosen) < target_n:
            shuffled = list(pool)
            rng.shuffle(shuffled)
            chosen.extend(shuffled[: target_n - len(chosen)])
        balanced.extend(chosen)

    rng.shuffle(balanced)
    assert len(balanced) == 1267, f"Expected 1267, got {len(balanced)}"
    OUT_PATH.write_text(json.dumps(balanced, ensure_ascii=False, indent=2), encoding="utf-8")

    # 4. Register in dataset_info.json
    info_path = PRIVATE_DIR / "dataset_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["agent_distill_balanced"] = {
        "file_name": "agent_distill_balanced.json",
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
    }
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(balanced)} balanced Agent trajectories (1:1 with ie_train) -> {OUT_PATH}")


if __name__ == "__main__":
    main()

"""Distill multi-turn MCP tool-calling trajectories from Teacher LLM with Rejection Sampling."""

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
    OPENAI_TOOL_SCHEMAS,
    SYSTEM_PROMPT,
    get_stores,
    is_refusal,
    run_agent_loop,
)

load_dotenv(PROJECT_ROOT / ".env")
PRIVATE_DIR = PROJECT_ROOT / "data" / "private"
CACHE_PATH = PRIVATE_DIR / "distill_raw_cache.jsonl"
OUT_PATH = PRIVATE_DIR / "agent_distill_train.json"
TOKENIZER_DIR = Path(os.getenv("BASE_MODEL_DIR", str(Path.home() / "models" / "Qwen3-1.7B")))

OUT_OF_SCOPE_QUESTIONS = [
    "核反应堆冷却剂主泵轴承温度异常升高是什么原因？",
    "工业六轴焊接机器人伺服电机报编码器故障怎么排查？",
    "高层电梯曳引机抱闸打滑有哪些常见故障现象？",
    "风力发电机叶片变桨系统液压站压力不足如何处理？",
    "大型离心式空气压缩机喘振报警通常是什么部件损坏？",
    "高铁动车组受电弓碳滑板异常磨损有哪些原因？",
    "数控加工中心主轴锥孔跳动超差如何诊断？",
    "光伏逆变器直流侧绝缘阻抗过低报警怎么处理？",
    "化工厂精馏塔再沸器管束泄漏有哪些典型现象？",
    "港口岸桥集装箱起重机起升机构钢丝绳断丝怎么排查？",
    "半导体光刻机晶圆传输机械手真空吸附失效是什么原因？",
    "地铁盾构机主驱动密封舱压力波动异常如何处理？",
    "燃煤电厂锅炉引风机叶片积灰振动过大怎么解决？",
    "医疗核磁共振超导磁体液氦蒸发过快有哪些故障？",
    "民航客机涡扇发动机低压压气机叶片损伤怎么检测？",
    "家用滚筒洗衣机排水泵不转且报E21错误码怎么办？",
    "中央空调冷水机组螺杆压缩机排气温度过高如何排查？",
    "注塑机合模机构液压锁模力不足有哪些常见原因？",
    "印刷机胶印滚筒叼纸牙排交接不准怎么调整？",
    "纺织厂喷气织机主喷嘴电磁阀响应延迟是什么故障？",
    "矿山皮带输送机滚筒包胶开裂打滑怎么处理？",
    "炼油厂催化裂化装置烟气轮机振动超标有哪些原因？",
    "造纸机烘缸旋转接头蒸汽泄漏怎么维修？",
    "食品无菌灌装机双氧水喷雾系统堵塞如何排查？",
    "船舶主机废气涡轮增压器喘振是什么部件故障？",
    "塔式起重机回转支承异响且力矩限制器报警怎么办？",
    "激光切割机光纤切割头保护镜片烧毁有哪些原因？",
    "污水处理厂曝气风机罗茨鼓风机齿轮箱异响怎么处理？",
    "自动化立体仓库堆垛机认址器激光测距失效如何排查？",
    "锂电池涂布机模头供料螺杆泵流量波动是什么原因？",
]

OOS_TEMPLATES = [
    "{equip}常见有哪些故障现象？",
    "如果{equip}出现{sym}，通常是哪个部件出了问题？",
    "知识图谱是否记录过{equip}发生{sym}的故障？",
    "{equip}报{sym}故障码应该怎么排查？",
]
OOS_EQUIPS = [
    "核反应堆蒸汽发生器", "工业协作机器人减速器", "变频器IGBT模块", "高压开关柜真空断路器",
    "风电齿轮箱行星架", "汽轮机调速汽门", "水轮机导水叶", "工业锅炉安全阀",
    "离心泵机械密封", "螺杆式空压机油气分离器", "液压机比例溢流阀", "自动化AGV激光雷达",
    "冷库氨制冷压缩机", "电解铝阳极效应控制器", "炼钢转炉氧枪升降机构", "水泥回转窑托轮",
    "煤矿井下局部通风机", "油田抽油机游梁轴承", "高铁牵引变流器", "无人机飞控IMU传感器",
]
OOS_SYMS = ["过流跳闸", "绝缘击穿", "喘振", "偏心振动", "气蚀", "失步", "烧蚀", "堵转"]


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s.strip().lower())


def build_forbidden_set(eval_items: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    """Return forbidden normalized questions and forbidden entity substrings from eval_set."""
    forbidden_q = {_norm(it["question"]) for it in eval_items}
    forbidden_ents: set[str] = set()
    for it in eval_items:
        q = str(it.get("question", ""))
        for ent in it.get("expected_entities", []):
            ent = str(ent).strip()
            if len(ent) >= 2:
                forbidden_ents.add(ent)
        # Extract potential Chinese entity phrases from question
        for tok in re.findall(r"[\u4e00-\u9fa5A-Za-z0-9]{2,}", q):
            if tok not in {"常见", "哪些", "故障", "现象", "设备", "部件", "知识", "图谱", "记录", "发生", "什么", "问题", "如果", "出现", "通常", "可能", "排查", "是否", "有过"}:
                forbidden_ents.add(tok)
    return forbidden_q, forbidden_ents


def generate_candidate_questions(seed: int = 42) -> list[dict[str, Any]]:
    """Generate ~800 diverse, leakage-free questions across all 5 categories."""
    rng = random.Random(seed)
    eval_items = json.loads((PRIVATE_DIR / "eval_set.json").read_text(encoding="utf-8"))
    triples = json.loads((PRIVATE_DIR / "triples.json").read_text(encoding="utf-8"))
    ie_train = json.loads((PRIVATE_DIR / "ie_train.json").read_text(encoding="utf-8"))

    forbidden_q, forbidden_ents = build_forbidden_set(eval_items)

    dev_to_faults: dict[str, list[str]] = {}
    fault_to_devs: dict[str, list[str]] = {}
    edge_set: set[tuple[str, str]] = set()
    for t in triples:
        h = str(t.get("h", "")).strip()
        tail = str(t.get("t", "")).strip()
        if not h or not tail:
            continue
        dev_to_faults.setdefault(h, [])
        if tail not in dev_to_faults[h]:
            dev_to_faults[h].append(tail)
        fault_to_devs.setdefault(tail, [])
        if h not in fault_to_devs[tail]:
            fault_to_devs[tail].append(h)
        edge_set.add((h, tail))

    def is_safe_entity(name: str) -> bool:
        if len(name) < 2:
            return False
        if name in forbidden_ents:
            return False
        return True

    candidates: list[dict[str, Any]] = []
    seen_q: set[str] = set()

    def add_cand(cat: str, q: str, expected: list[str], should_refuse: bool = False) -> None:
        nq = _norm(q)
        if nq in forbidden_q or nq in seen_q:
            return
        seen_q.add(nq)
        candidates.append(
            {
                "id": f"distill_{len(candidates):04d}",
                "category": cat,
                "question": q,
                "expected_entities": expected,
                "should_refuse": should_refuse,
            }
        )

    # 1. single_hop (~220)
    safe_devs = [d for d in dev_to_faults if is_safe_entity(d)]
    rng.shuffle(safe_devs)
    sh_templates = [
        "{dev}常见有哪些故障现象？",
        "请查询知识图谱中{dev}可能出现的故障现象。",
        "{dev}在故障记录中有哪些异常表现？",
    ]
    for d in safe_devs[:220]:
        q = rng.choice(sh_templates).format(dev=d)
        add_cand("single_hop", q, dev_to_faults[d])

    # 2. reverse_lookup (~180)
    safe_faults = [f for f in fault_to_devs if is_safe_entity(f)]
    rng.shuffle(safe_faults)
    rl_templates = [
        "出现{flt}故障现象时，通常是哪些设备或部件出了问题？",
        "哪些部件会导致{flt}？",
        "如果车辆出现{flt}，应该重点排查哪些设备？",
    ]
    for flt in safe_faults[:180]:
        q = rng.choice(rl_templates).format(flt=flt)
        add_cand("reverse_lookup", q, fault_to_devs[flt])

    # 3. fuzzy_colloquial (~130) from ie_train texts
    rng.shuffle(ie_train)
    for item in ie_train:
        if sum(1 for c in candidates if c["category"] == "fuzzy_colloquial") >= 130:
            break
        text = str(item.get("input", "")).strip()
        outs = json.loads(item["output"])
        if not outs or len(text) < 15 or len(text) > 120:
            continue
        ents = []
        for o in outs:
            for k in ("head", "tail"):
                v = str(o.get(k, "")).strip()
                if v and v not in ents:
                    ents.append(v)
        if any(e in forbidden_ents for e in ents):
            continue
        # Strip numeric report prefix like "62号汽车故障报告综合情况:故障现象:"
        clean_text = re.sub(r"^\d+号汽车故障报告[^:：]*[:：]\s*", "", text)
        clean_text = re.sub(r"^故障现象[:：]\s*", "", clean_text).strip()
        if len(clean_text) < 8:
            continue
        q = f"车子遇到这种情况：{clean_text} 这可能是什么部件故障？"
        add_cand("fuzzy_colloquial", q, ents)

    # 4. false_premise (~140)
    all_faults = list(fault_to_devs.keys())
    rng.shuffle(safe_devs)
    fp_templates = [
        "知识图谱是否记录过{dev}发生{flt}的故障？",
        "请问{dev}是不是出现过{flt}故障？如果不是，它实际有哪些故障记录？",
    ]
    fp_count = 0
    for d in safe_devs:
        if fp_count >= 140:
            break
        for _ in range(5):
            flt = rng.choice(all_faults)
            if (d, flt) not in edge_set and is_safe_entity(flt):
                q = rng.choice(fp_templates).format(dev=d, flt=flt)
                add_cand("false_premise", q, dev_to_faults[d])
                fp_count += 1
                break

    # 5. out_of_scope (~140)
    for q in OUT_OF_SCOPE_QUESTIONS:
        add_cand("out_of_scope", q, [], should_refuse=True)
    for eq in OOS_EQUIPS:
        for sym in rng.sample(OOS_SYMS, 5):
            q = rng.choice(OOS_TEMPLATES).format(equip=eq, sym=sym)
            add_cand("out_of_scope", q, [], should_refuse=True)
            if sum(1 for c in candidates if c["category"] == "out_of_scope") >= 140:
                break
        if sum(1 for c in candidates if c["category"] == "out_of_scope") >= 140:
            break

    return candidates


def passes_rejection_sampling(item: dict[str, Any], resp_dict: dict[str, Any]) -> tuple[bool, str]:
    """Apply strict Rejection Sampling rules to a teacher trajectory."""
    tool_calls = resp_dict.get("tool_calls", [])
    answer = str(resp_dict.get("answer", "")).strip()
    cat = item["category"]
    expected = [str(e).strip() for e in item.get("expected_entities", []) if str(e).strip()]

    if not answer or len(tool_calls) == 0:
        return False, "no_answer_or_no_tool"

    # Check all tool calls succeeded without error
    for tc in tool_calls:
        res = tc.get("result")
        if isinstance(res, dict) and "error" in res:
            return False, "tool_error"

    if cat == "out_of_scope":
        if not is_refusal(answer):
            return False, "oos_did_not_refuse"
        return True, "ok"

    if cat == "false_premise":
        called_verify = any(tc.get("tool") == "verify_fault_relation" for tc in tool_calls)
        if not called_verify:
            return False, "fp_no_verify"
        negated = any(m in answer for m in FALSE_PREMISE_NEGATION_MARKERS)
        hits = sum(1 for e in expected if e.lower() in answer.lower())
        if not (negated and hits >= 1):
            return False, "fp_no_negate_or_missing_real"
        return True, "ok"

    # single_hop, reverse_lookup, fuzzy_colloquial
    if is_refusal(answer):
        return False, "unexpected_refusal"
    if expected:
        hits = sum(1 for e in expected if e.lower() in answer.lower())
        if hits < 1:
            return False, "missing_expected_entity"
    return True, "ok"


def to_sharegpt_sample(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Convert OpenAI messages trace into LLaMA-Factory ShareGPT + tools format."""
    conversations: list[dict[str, str]] = []
    i = 0
    # Skip leading system message (stored in top-level `system` field)
    if messages and messages[0].get("role") == "system":
        i = 1

    while i < len(messages):
        msg = messages[i]
        role = msg.get("role")
        if role == "user":
            conversations.append({"from": "human", "value": str(msg.get("content", ""))})
            i += 1
        elif role == "assistant":
            tcs = msg.get("tool_calls") or []
            if tcs:
                if len(tcs) == 1:
                    fn = tcs[0]["function"]
                    fc_obj = {"name": fn["name"], "arguments": json.loads(fn["arguments"])}
                else:
                    fc_obj = [
                        {"name": tc["function"]["name"], "arguments": json.loads(tc["function"]["arguments"])}
                        for tc in tcs
                    ]
                conversations.append({"from": "function_call", "value": json.dumps(fc_obj, ensure_ascii=False)})
                # Gather consecutive tool messages into one observation to strictly alternate odd/even
                obs_parts: list[str] = []
                j = i + 1
                while j < len(messages) and messages[j].get("role") == "tool":
                    obs_parts.append(str(messages[j].get("content", "")))
                    j += 1
                if not obs_parts:
                    return None
                obs_val = obs_parts[0] if len(obs_parts) == 1 else json.dumps(
                    [json.loads(p) for p in obs_parts], ensure_ascii=False
                )
                conversations.append({"from": "observation", "value": obs_val})
                i = j
            else:
                content = str(msg.get("content", "")).strip()
                if not content:
                    return None
                conversations.append({"from": "gpt", "value": content})
                i += 1
        else:
            return None

    if not conversations or conversations[-1]["from"] != "gpt":
        return None

    return {
        "system": SYSTEM_PROMPT,
        "tools": json.dumps(OPENAI_TOOL_SCHEMAS, ensure_ascii=False),
        "conversations": conversations,
    }


def estimate_tokens(tokenizer: Any, sample: dict[str, Any]) -> int:
    """Estimate total token count of a ShareGPT sample."""
    parts = [sample["system"], sample["tools"]]
    for c in sample["conversations"]:
        parts.append(c["value"])
    return len(tokenizer.encode("\n".join(parts), add_special_tokens=False))


def main() -> None:
    api_key = os.getenv("LLM_API_KEY", "")
    base_url = os.getenv("LLM_BASE_URL", "https://api.siliconflow.cn/v1")
    teacher_model = os.getenv("TEACHER_MODEL", "Qwen/Qwen3-32B")
    if not api_key:
        raise ValueError("LLM_API_KEY missing in .env")

    # Warm up local stores once before multithreading
    get_stores()
    candidates = generate_candidate_questions(seed=42)
    print(f"Generated {len(candidates)} candidate questions:", Counter(c["category"] for c in candidates))

    # Load existing cache
    cached: dict[str, dict[str, Any]] = {}
    if CACHE_PATH.exists():
        for line in CACHE_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cached[row["id"]] = row
    print(f"Loaded {len(cached)} cached teacher trajectories.")

    todo = [c for c in candidates if c["id"] not in cached]
    if todo:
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
            with ThreadPoolExecutor(max_workers=6) as pool:
                futures = {pool.submit(_worker, item): item for item in todo}
                done = 0
                for fut in as_completed(futures):
                    item = futures[fut]
                    done += 1
                    try:
                        res = fut.result()
                        cached[item["id"]] = res
                        f_cache.write(json.dumps(res, ensure_ascii=False) + "\n")
                        f_cache.flush()
                    except Exception as exc:
                        print(f"[WARN] {item['id']} failed: {exc}")
                    if done % 50 == 0 or done == len(todo):
                        print(f"Teacher progress: {done}/{len(todo)}")

    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), trust_remote_code=True)
    reject_reasons: Counter[str] = Counter()
    accepted: list[dict[str, Any]] = []
    accepted_cats: Counter[str] = Counter()

    for item in candidates:
        row = cached.get(item["id"])
        if not row:
            reject_reasons["missing_cache"] += 1
            continue
        ok, reason = passes_rejection_sampling(item, row)
        if not ok:
            reject_reasons[reason] += 1
            continue
        sg = to_sharegpt_sample(row["messages"])
        if sg is None:
            reject_reasons["sharegpt_format_error"] += 1
            continue
        n_tok = estimate_tokens(tokenizer, sg)
        if n_tok > 1400:
            reject_reasons["over_1400_tokens"] += 1
            continue
        accepted.append(sg)
        accepted_cats[item["category"]] += 1

    OUT_PATH.write_text(json.dumps(accepted, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Rejection Sampling complete: accepted={len(accepted)}/{len(candidates)}")
    print("Accepted by category:", dict(accepted_cats))
    print("Rejected reasons:", dict(reject_reasons))


if __name__ == "__main__":
    main()

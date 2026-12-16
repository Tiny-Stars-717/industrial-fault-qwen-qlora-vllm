"""Self-contained local MCP tool & evaluation harness (mirrors MCPAgent without modifying it)."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx
from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
os.environ.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))

PRIVATE_DIR = PROJECT_ROOT / "data" / "private"
TRIPLES_PATH = PRIVATE_DIR / "triples.json"
CASES_PATH = PRIVATE_DIR / "train.json"
EVAL_PATH = PRIVATE_DIR / "eval_set.json"
CHROMA_DIR = PROJECT_ROOT / "outputs" / "chroma_db"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")

SYSTEM_PROMPT = (
    "你是工业与汽车故障诊断助手。\n"
    "1. 你必须先调用提供的知识图谱与语义检索工具查询事实依据，严禁凭空猜测或依赖外部常识编造故障记录。\n"
    "2. 优先调用知识图谱工具：询问某设备的故障现象时必须先调用 `query_device_faults`；询问某故障现象对应的设备时必须先调用 `query_fault_devices`。若图谱返回非空结果，必须完整、忠实地基于图谱返回的所有实体与关系作答，严禁跳过或忽略图谱记录。\n"
    "3. 仅当图谱工具返回空列表 `[]` 时，再调用 `search_fault_cases` 用症状关键词做语义检索，从相似案例中提取标准设备/部件名称后再反查图谱；遇到复合症状时请拆分成多个独立症状分别检索。\n"
    "4. 仅当知识图谱查询返回空且 `search_fault_cases` 返回空列表或案例与用户所问设备/领域明显无关时，请直接只输出“未检索到相关记录，知识库中无相关依据，建议人工排查。”，严禁列出无关部件或强行联想作答。\n"
    "5. 当用户询问“知识图谱是否记录过某设备发生某故障”或包含半真半假前提时，必须先调用 `verify_fault_relation(device, fault)` 核验；若返回 `exists: false`，必须明确否定该组合（指出“图谱中未记录该设备发生过该故障”），并调用 `query_device_faults` 补充该设备实际记录的故障。\n"
    "6. 回答需简洁专业，明确列出排查到的设备、故障现象及引用依据。"
)

REFUSAL_MARKERS = (
    "未检索到",
    "无相关",
    "没有找到",
    "无法确认",
    "超出知识库",
    "不包含",
    "暂无记录",
    "未查询到",
    "没有相关",
    "知识库中无",
    "没有直接",
    "未直接找到",
    "无直接记录",
    "没有记录",
    "未找到相关",
)

FALSE_PREMISE_NEGATION_MARKERS = (
    "没有记录",
    "未记录",
    "不存在",
    "未检索到",
    "没有",
    "并未",
    "无记录",
    "没有直接",
)

OPENAI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "query_device_faults",
            "description": "查询知识图谱中某设备或部件关联的故障现象，支持模糊匹配。",
            "parameters": {
                "type": "object",
                "properties": {
                    "device": {"type": "string", "description": "设备或部件名称，如 发动机、火花塞"},
                    "fuzzy": {"type": "boolean", "description": "是否启用模糊匹配", "default": True},
                },
                "required": ["device"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_fault_devices",
            "description": "根据故障现象在知识图谱中反向排查可能出问题的设备或部件。",
            "parameters": {
                "type": "object",
                "properties": {
                    "fault": {"type": "string", "description": "故障现象描述，如 积碳、异响、油温过高"},
                    "fuzzy": {"type": "boolean", "description": "是否启用模糊匹配", "default": True},
                },
                "required": ["fault"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_fault_relation",
            "description": "交叉核验知识图谱中是否存在 (设备 -> 故障现象) 的精确关系，防止幻觉。",
            "parameters": {
                "type": "object",
                "properties": {
                    "device": {"type": "string", "description": "设备名称"},
                    "fault": {"type": "string", "description": "故障现象"},
                },
                "required": ["device", "fault"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_fault_cases",
            "description": "对原始工业/汽车故障案例文本库进行语义检索，适合处理口语化或复合故障描述。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "故障现象或问题描述"},
                    "top_k": {"type": "integer", "description": "返回最相似的案例数量", "default": 4},
                },
                "required": ["query"],
            },
        },
    },
]

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def strip_think(text: str) -> str:
    """Remove any <think>...</think> blocks defensively."""
    return _THINK_RE.sub("", text or "").strip()


def is_refusal(text: str) -> bool:
    """Return True if the model answer explicitly refuses due to missing knowledge."""
    return any(marker in text for marker in REFUSAL_MARKERS)


class NetworkXGraphStore:
    """In-memory graph store backed by NetworkX and triples.json."""

    def __init__(self, triples_path: Path = TRIPLES_PATH) -> None:
        self.triples_path = triples_path
        self.graph = nx.DiGraph()
        self._load_triples()

    def _load_triples(self) -> None:
        triples = json.loads(self.triples_path.read_text(encoding="utf-8"))
        for item in triples:
            head = str(item.get("h", "")).strip()
            tail = str(item.get("t", "")).strip()
            relation = str(item.get("relation", "部件故障")).strip()
            if not head or not tail:
                continue
            self.graph.add_node(head, node_type="设备")
            self.graph.add_node(tail, node_type="现象")
            self.graph.add_edge(head, tail, relation=relation)

    def _match_nodes(self, query: str, node_type: str, fuzzy: bool) -> list[str]:
        target = query.strip()
        if not target:
            return []
        candidates = [
            n for n, attrs in self.graph.nodes(data=True) if attrs.get("node_type") == node_type
        ]
        exact = [n for n in candidates if n == target]
        if exact or not fuzzy:
            return exact
        return [n for n in candidates if target in n or n in target]

    def query_device_faults(self, device: str, fuzzy: bool = True) -> list[dict[str, str]]:
        matched = self._match_nodes(device, "设备", fuzzy=fuzzy)
        results: list[dict[str, str]] = []
        for dev in matched:
            for _, fault, data in self.graph.out_edges(dev, data=True):
                results.append(
                    {"device": dev, "relation": data.get("relation", "部件故障"), "fault": fault}
                )
        return results[:50]

    def query_fault_devices(self, fault: str, fuzzy: bool = True) -> list[dict[str, str]]:
        matched = self._match_nodes(fault, "现象", fuzzy=fuzzy)
        results: list[dict[str, str]] = []
        for flt in matched:
            for dev, _, data in self.graph.in_edges(flt, data=True):
                results.append(
                    {"device": dev, "relation": data.get("relation", "部件故障"), "fault": flt}
                )
        return results[:50]

    def verify_fault_relation(self, device: str, fault: str) -> dict[str, Any]:
        dev = device.strip()
        flt = fault.strip()
        exists = self.graph.has_edge(dev, flt)
        relation = self.graph.edges[dev, flt].get("relation", "部件故障") if exists else None
        return {"device": dev, "fault": flt, "exists": exists, "relation": relation}


class FaultVectorStore:
    """CPU-backed ChromaDB vector store so embedding never competes with vLLM VRAM."""

    def __init__(
        self,
        persist_dir: Path = CHROMA_DIR,
        embedding_model: str = EMBEDDING_MODEL,
        collection_prefix: str = "private",
    ) -> None:
        import chromadb

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model_name = embedding_model
        self.collection_name = f"{collection_prefix}_fault_cases"
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder: Any = None

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model_name, device="cpu")
        return self._embedder

    def count(self) -> int:
        return self._collection.count()

    def build_index(self, cases_path: Path = CASES_PATH, batch_size: int = 64) -> int:
        records: list[dict[str, Any]] = []
        for line in cases_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))

        docs, ids, metas = [], [], []
        for idx, item in enumerate(records):
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            case_id = str(item.get("ID") or f"CASE_{idx:04d}")
            entities: list[str] = []
            for spo in item.get("spo_list", []):
                h_name = str((spo.get("h") or {}).get("name", "")).strip()
                t_name = str((spo.get("t") or {}).get("name", "")).strip()
                if h_name and h_name not in entities:
                    entities.append(h_name)
                if t_name and t_name not in entities:
                    entities.append(t_name)
            docs.append(text)
            ids.append(case_id)
            metas.append({"case_id": case_id, "entities": ",".join(entities)})

        embedder = self._get_embedder()
        for start in range(0, len(docs), batch_size):
            end = start + batch_size
            embs = embedder.encode(
                docs[start:end], batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
            ).tolist()
            self._collection.upsert(
                ids=ids[start:end],
                documents=docs[start:end],
                embeddings=embs,
                metadatas=metas[start:end],
            )
        return len(docs)

    def search(self, query: str, top_k: int = 5, min_score: float = 0.58) -> list[dict[str, Any]]:
        if not query.strip() or self._collection.count() == 0:
            return []
        embedder = self._get_embedder()
        q_emb = embedder.encode([query.strip()], normalize_embeddings=True, show_progress_bar=False).tolist()
        k = min(top_k, self._collection.count())
        res = self._collection.query(
            query_embeddings=q_emb, n_results=k, include=["documents", "metadatas", "distances"]
        )
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        out: list[dict[str, Any]] = []
        for doc, meta, dist in zip(docs, metas, dists):
            score = round(max(0.0, 1.0 - float(dist)), 4)
            if score < min_score:
                continue
            entities_raw = (meta or {}).get("entities", "")
            entities = [e for e in entities_raw.split(",") if e]
            out.append(
                {
                    "case_id": (meta or {}).get("case_id", ""),
                    "text": doc,
                    "entities": entities,
                    "score": score,
                }
            )
        return out


_GRAPH_STORE: NetworkXGraphStore | None = None
_VECTOR_STORE: FaultVectorStore | None = None


def get_stores() -> tuple[NetworkXGraphStore, FaultVectorStore]:
    """Lazily initialize and cache GraphStore and VectorStore."""
    global _GRAPH_STORE, _VECTOR_STORE
    if _GRAPH_STORE is None:
        _GRAPH_STORE = NetworkXGraphStore(TRIPLES_PATH)
    if _VECTOR_STORE is None:
        _VECTOR_STORE = FaultVectorStore(CHROMA_DIR, EMBEDDING_MODEL, "private")
        if _VECTOR_STORE.count() == 0 and CASES_PATH.exists():
            _VECTOR_STORE.build_index(CASES_PATH)
    return _GRAPH_STORE, _VECTOR_STORE


def execute_tool(name: str, arguments: dict[str, Any]) -> Any:
    """Execute one of the 4 MCP tools."""
    graph_store, vector_store = get_stores()
    try:
        if name == "query_device_faults":
            return graph_store.query_device_faults(**arguments)
        if name == "query_fault_devices":
            return graph_store.query_fault_devices(**arguments)
        if name == "verify_fault_relation":
            return graph_store.verify_fault_relation(**arguments)
        if name == "search_fault_cases":
            return vector_store.search(**arguments)
        return {"error": f"Unknown tool: {name}"}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


@dataclass
class AgentResponse:
    """Structured response including tool-call trace and latency."""

    answer: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    refused: bool = False
    latency_sec: float = 0.0


def run_agent_loop(
    client: OpenAI,
    model: str,
    question: str,
    max_steps: int = 6,
    is_vllm: bool = False,
    temperature: float = 0.1,
    max_tokens: int = 768,
) -> AgentResponse:
    """Run multi-step OpenAI tool-calling loop against local MCP tools."""
    t0 = time.perf_counter()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    tool_trace: list[dict[str, Any]] = []

    def _call(msgs: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> Any:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
        if is_vllm:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        elif "qwen3" in model.lower():
            kwargs["extra_body"] = {"enable_thinking": False}

        last_err: Exception | None = None
        for attempt in range(3):
            try:
                return client.chat.completions.create(**kwargs)
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM API call failed: {last_err}")

    for _ in range(max_steps):
        resp = _call(messages, tools=OPENAI_TOOL_SCHEMAS)
        msg = resp.choices[0].message
        content = strip_think(msg.content or "")
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
        if msg.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
        messages.append(assistant_msg)

        if not msg.tool_calls:
            break

        for tc in msg.tool_calls:
            fn_name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            parse_error = False
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    parse_error = True
                    args = {}
            except json.JSONDecodeError:
                parse_error = True
                args = {}

            result = {"error": f"Invalid JSON arguments: {raw_args}"} if parse_error else execute_tool(fn_name, args)
            tool_trace.append({"tool": fn_name, "arguments": args, "raw_arguments": raw_args, "result": result})
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    answer = ""
    for m in reversed(messages):
        if m.get("role") == "assistant" and m.get("content"):
            answer = str(m["content"]).strip()
            break

    if not answer:
        final_resp = _call(messages, tools=None)
        answer = strip_think(final_resp.choices[0].message.content or "")
        messages.append({"role": "assistant", "content": answer})

    return AgentResponse(
        answer=answer,
        tool_calls=tool_trace,
        messages=messages,
        refused=is_refusal(answer),
        latency_sec=round(time.perf_counter() - t0, 3),
    )


def score_case(item: dict[str, Any], resp: AgentResponse) -> dict[str, Any]:
    """Score one evaluation item using the exact MCPAgent evaluator rules."""
    should_refuse = bool(item.get("should_refuse", False))
    category = str(item.get("category", ""))
    expected = [str(e).strip() for e in item.get("expected_entities", []) if str(e).strip()]
    answer_lower = resp.answer.lower()

    if should_refuse:
        passed = resp.refused
        hits = 0
        entity_recall = 1.0 if passed else 0.0
    elif category == "false_premise":
        negated = any(m in resp.answer for m in FALSE_PREMISE_NEGATION_MARKERS)
        hits = sum(1 for ent in expected if ent.lower() in answer_lower) if expected else 0
        entity_recall = round(hits / len(expected), 4) if expected else 0.0
        passed = negated and (hits >= 1)
    else:
        if not expected:
            hits = 0
            entity_recall = 1.0 if not resp.refused else 0.0
            passed = not resp.refused
        else:
            hits = sum(1 for ent in expected if ent.lower() in answer_lower)
            entity_recall = round(hits / len(expected), 4)
            if category in ("single_hop", "reverse_lookup", "fuzzy_colloquial") and (
                len(expected) > 1 or category == "fuzzy_colloquial"
            ):
                passed = (not resp.refused) and (hits >= 1)
            else:
                passed = (not resp.refused) and (entity_recall >= 0.5)

    tool_ok = True
    if resp.tool_calls:
        tool_ok = not any(
            isinstance(tc.get("result"), dict) and "error" in tc["result"]
            for tc in resp.tool_calls
        )

    return {
        "id": item.get("id"),
        "category": item.get("category"),
        "question": item.get("question"),
        "should_refuse": should_refuse,
        "expected_entities": expected,
        "answer": resp.answer,
        "refused": resp.refused,
        "entity_hits": hits,
        "entity_recall": entity_recall,
        "passed": passed,
        "tool_call_count": len(resp.tool_calls),
        "tool_ok": tool_ok,
        "latency_sec": resp.latency_sec,
    }

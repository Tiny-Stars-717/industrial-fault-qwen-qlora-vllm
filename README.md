# 面向工业故障诊断与 Agent 工具调用的 Qwen 小模型蒸馏、QLoRA 微调与 vLLM 部署

本项目构建了一套在**单卡 8GB 显存（RTX 4060 Laptop）**原生 Ubuntu 环境下可完整复现的垂直领域小模型工程闭环：从**结构化信息抽取（IE）数据构造**、**Teacher 模型多轮工具调用轨迹蒸馏与 Rejection Sampling 清洗**、**QLoRA 联合微调与消融实验**，到 **vLLM 动态多 LoRA 挂载 + Prefix Caching 部署**，最终接入 [`MCPAgent`](https://github.com/Tiny-Stars-717/industrial-fault-graphrag-mcp) 40 题 5 大类评测体系完成端到端闭环验证。

> **双仓库联动**：本项目负责离线数据工程、模型微调与私有化推理服务；在线 GraphRAG + MCP 工具编排与前端交互见配套仓库 `MCPAgent`。

---

## 1. 端到端系统架构

```mermaid
flowchart LR
    A["私有故障语料<br/>(1,491 条 JSONL + 知识图谱)"] --> B["Stage 1A: 结构化 IE 切分<br/>train 1,267 / val 75 / test 149"]
    A --> C["Stage 1B: Teacher 蒸馏<br/>(Qwen3-32B + 4 个 MCP 工具)"]
    C --> D["Rejection Sampling 清洗<br/>789 候选 -> 482 条高质量轨迹"]
    B --> E["防数据泄露校验<br/>(0 题/实体交集)"]
    D --> E
    E --> F["LLaMA-Factory QLoRA 微调<br/>(4-bit NF4 + paged_adamw_8bit)"]
    F --> G["vLLM 私有化推理服务<br/>(Dynamic LoRA + Prefix Caching)"]
    G --> H["离线抽取评测 (149 条)<br/>& 端到端 Agent 评测 (40 题 5 类)"]
```

---

## 2. 数据工程与防泄露机制

### 2.1 结构化信息抽取数据集（`scripts/build_ie_dataset.py`）
- 读取 1,491 条原始汽车故障报告，固定随机种子（`seed=42`）按 **85% / 5% / 10%** 切分为：
  - `ie_train.json`：**1,267 条**
  - `ie_val.json`：**75 条**
  - `ie_test.json`：**149 条**（严格留作离线评测）
- 将旧版分号拼接输出升级为标准 JSON 数组（`[{"head": ..., "relation": ..., "tail": ...}]`）。

### 2.2 Agent 工具调用轨迹蒸馏与 Rejection Sampling（`scripts/distill_agent_trajectories.py`）
- 仅基于 `ie_train` 语料与图谱三元组构建 **789 条** 5 大类候选问题，接入 `MCPAgent` 的 4 个工具定义（`query_device_faults`、`query_fault_devices`、`verify_fault_relation`、`search_fault_cases`），调用云端 Teacher API（SiliconFlow `Qwen/Qwen3-32B`）合成多轮推理轨迹。
- **Rejection Sampling 5 重过滤**（789 候选 → 保留 **482 条**高质量轨迹，过滤率 38.9%）：
  1. 工具调用参数必须为合法 JSON 且执行无报错；
  2. `false_premise`（半真半假核验）必须调用 `verify_fault_relation` 且明确否定错误前提并补充真实故障；
  3. `out_of_scope`（库外负样本）必须检索后明确拒答；
  4. `single_hop / reverse_lookup / fuzzy_colloquial` 必须命中真实目标实体且不误拒答；
  5. 使用目标模型 Tokenizer 校验总长度 `<= 1,400 tokens`（适配 `cutoff_len: 1536`）。
- **留存分布**：`single_hop` 193、`reverse_lookup` 161、`false_premise` 54、`fuzzy_colloquial` 49、`out_of_scope` 25；过滤原因主要为超长（94）、半真半假未核验/漏真值（83）、库外未拒答（88）等。
- **零泄露校验（`scripts/check_leakage.py`）**：已验证 `ie_train` 与 `ie_test` 无样本重合，且 `agent_distill_train`（482 条）与 `eval_set.json`（40 题）零题目交集。

---

## 3. 实验结果（RTX 4060 Laptop 8GB 实测）

当前已完成 **`Qwen/Qwen3-1.7B`** 全链路实测（`configs/qwen3_4b_qlora_joint.yaml` 已同步提供用于 4B 扩展训练）。

### 表 1：结构化信息抽取测试集对比（`ie_test.json`，149 条）

| 实验 / 模型方案 | JSON 格式合法率 | Precision | Recall | Micro-F1 | 平均耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B`（原生基座，Exp 0） | 79.19% | 0.00% | 0.00% | 0.00% | 5.456s |
| `Qwen3-1.7B + QLoRA`（纯抽取，Exp 1） | **97.32%** | 54.65% | **44.59%** | **49.11%** | 2.154s |
| `Qwen3-1.7B + QLoRA`（联合蒸馏，Exp 2） | 95.97% | **55.97%** | 41.68% | 47.78% | **2.015s** |

> 零样本基座几乎无法对齐领域三元组关系定义与实体边界（F1 = 0%）；经 QLoRA 微调后 JSON 合法率由 79.19% 跃升至 **97.32%**，Micro-F1 提升至 **49.11%**，推理耗时降低 **60%+**。

### 表 2：40 题 5 大类端到端 Agent 评测 + vLLM 推理性能

| 实验 / 模型方案 | 综合准确率 | 可答准确率 | 库外拒答率 | 工具调用成功率 | 平均耗时 | 显存占用（含 KV Cache） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B`（原生基座 + vLLM，Exp 0） | 70.0% | 75.0% | 50.0% | **100.0%** | 1.829s | ~5.3 GB |
| `Qwen3-1.7B + QLoRA`（纯抽取，Exp 1） | 40.0% | 43.75% | 25.0% | 60.0% | 1.178s | ~5.3 GB |
| `Qwen3-1.7B + QLoRA`（联合蒸馏，Exp 2） | 60.0% | 65.62% | 37.5% | 85.0% | 1.565s | ~5.3 GB |
| `Qwen3-8B`（云端 API 标杆参照） | **92.5%** | — | **100.0%** | **100.0%** | 5.723s | 云端 |

**5 大类细分准确率对比**：
- **Exp 0（Base）**：`single_hop` 91.7% | `reverse_lookup` 100.0% | `fuzzy_colloquial` 40.0% | `false_premise` 20.0% | `out_of_scope` 50.0%
- **Exp 1（Pure IE）**：`single_hop` 33.3% | `reverse_lookup` 70.0% | `fuzzy_colloquial` 40.0% | `false_premise` 20.0% | `out_of_scope` 25.0%
- **Exp 2（Joint）**：`single_hop` **91.7%** | `reverse_lookup` 80.0% | `fuzzy_colloquial` 20.0% | `false_premise` 20.0% | `out_of_scope` 37.5%

### 表 3：vLLM `--enable-prefix-caching` 加速对比（`fault-agent`，8 条多轮 Agent 请求）

| 推理配置 | Warmup TTFT | 稳态平均 TTFT | 平均总延迟 | TTFT 提速 |
| :--- | :---: | :---: | :---: | :---: |
| Prefix Caching **OFF** | 203.1 ms | 140.9 ms | 601.6 ms | 1.00× |
| Prefix Caching **ON** | **76.2 ms** | **39.9 ms** | **500.7 ms** | **3.53× (-71.7%)** |

### 消融与误差分析（核心工程发现）
1. **纯 IE 微调导致严重的工具调用灾难性遗忘（Catastrophic Forgetting）**：Exp 1 仅用 1,267 条抽取数据微调后，工具调用成功率从 100% 跌至 60%，端到端准确率从 70% 腰斩至 40%。
2. **联合蒸馏有效挽回多任务能力**：Exp 2 混入 482 条蒸馏轨迹后，工具调用成功率回升至 **85%**（`single_hop` 恢复至 91.7%），综合准确率回升 **+20 个百分点**，同时保持了 47.78% 的抽取 F1。
3. **Exp 2 相比 Base 仍有 -10% 差距的原因与改进方向**：
   - `ie_train`（1,267）与 `agent_distill_train`（482）比例失衡（2.6:1），且 `out_of_scope`（25 条）与 `fuzzy_colloquial`（49 条）占比偏低，导致 1.7B 模型在 6/40 题上未触发工具调用（`tools=0`）；
   - 后续只需对 Agent 轨迹按 1:1 过采样、补充拒答/半真半假样本，并切换至 `configs/qwen3_4b_qlora_joint.yaml`（`Qwen3-4B`），即可在 8GB 显存内进一步逼近云端 8B 标杆。

---

## 4. 目录结构

```text
qwen/
├── README.md                       # 项目文档与实测报告
├── configs/                        # LLaMA-Factory QLoRA 训练配置
│   ├── qwen3_1.7b_qlora_ie.yaml    # Exp 1：纯抽取微调
│   ├── qwen3_1.7b_qlora_joint.yaml # Exp 2：抽取 + Agent 轨迹联合微调
│   └── qwen3_4b_qlora_joint.yaml   # Qwen3-4B 扩展配置（8GB 显存安全）
├── data/
│   ├── sample/                     # 脱敏示例数据（可公开）
│   └── private/                    # 私有数据与衍生训练集（已 gitignore）
├── eval/                           # 本地 MCP 评测夹具与评测脚本
│   ├── mcp_harness.py
│   ├── eval_ie.py
│   ├── eval_agent_e2e.py
│   ├── bench_vllm.py
│   └── results/                    # 聚合评测指标 JSON（无私有文本）
├── reference/
│   └── convert_for_glm.py          # 旧版 ChatGLM-6B 转换脚本参照
└── scripts/                        # 数据工程与防泄露脚本
    ├── build_ie_dataset.py
    ├── distill_agent_trajectories.py
    └── check_leakage.py
```

---

## 5. 快速复现指南

```bash
# 1. 构建结构化抽取数据集并注册 dataset_info.json
python scripts/build_ie_dataset.py

# 2. 调用 Teacher 模型蒸馏 Agent 轨迹（带 Rejection Sampling）并校验零泄露
python scripts/distill_agent_trajectories.py
python scripts/check_leakage.py

# 3. QLoRA 训练（Exp 1 与 Exp 2）
llamafactory-cli train configs/qwen3_1.7b_qlora_ie.yaml
llamafactory-cli train configs/qwen3_1.7b_qlora_joint.yaml

# 4. 启动 vLLM（动态挂载多 LoRA + Prefix Caching）
vllm serve /path/to/Qwen3-1.7B \
  --served-model-name qwen3-1.7b-base \
  --dtype bfloat16 \
  --enable-lora \
  --lora-modules fault-ie=outputs/qwen3_1.7b_qlora_ie fault-agent=outputs/qwen3_1.7b_qlora_joint \
  --max-lora-rank 16 \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.75 \
  --max-model-len 4096 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --port 8000

# 5. 运行全量评测与 Prefix Caching 基准
python eval/eval_ie.py --model fault-agent --label exp2_joint_qlora
python eval/eval_agent_e2e.py --model fault-agent --label exp2_joint_qlora
python eval/bench_vllm.py --model fault-agent --mode prefix_caching_on
```

---

## 6. 配套仓库

- **在线 GraphRAG + MCP Agent 编排与 Streamlit 交互前端**：[industrial-fault-graphrag-mcp](https://github.com/Tiny-Stars-717/industrial-fault-graphrag-mcp)（本仓库微调后的 `vLLM` 服务可直接通过 OpenAI 兼容接口接入该前端与评测框架）。

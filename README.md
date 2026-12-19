# Qwen3-4B | 信息抽取、工具调用与低显存部署

在 RTX 4060 Laptop（8 GB）上，用 QLoRA 比较单任务与联合训练，观察结构化抽取和多轮工具调用能否同时改善。推理采用 vLLM、AWQ 与 LoRA。

[训练配置](configs/) · [数据检查](scripts/check_leakage.py) · [评测汇总](eval/results/) · [推理测量](eval/bench_vllm.py)

### 联合训练带来了什么？

```mermaid
xychart-beta
    title "Agent tasks passed (40 questions)"
    x-axis ["Base", "IE only", "Joint 1:1"]
    y-axis "Passed" 0 --> 40
    bar [26, 21, 32]
```

| 配置 | Agent 通过数 | 抽取 JSON 合法率 | 三元组 Micro-F1 |
|---|---:|---:|---:|
| 基座 | 26/40 | 83.22% | 0.00% |
| 纯抽取 | 21/40 | **97.32%** | 49.06% |
| 联合训练 | **32/40** | 95.97% | **49.49%** |

联合训练比基座多通过 6 题。纯抽取的格式合规率最高，但格式正确不代表实体和关系正确。两个评测集分别有 40 题和 149 条样本，结果只适用于当前任务和判分规则。

**无需 GPU 的公开验证**　用 Python 3.10+ 在仓库根目录运行 `python eval/report.py`，可从已发布的聚合 JSON 重建对比表。命令不访问网络，也不读取私有样本。完整训练需要自行准备获授权的语料、模型权重与推理服务，公开仓库无法直接重现私有实验。

## 1. 端到端系统架构

```mermaid
flowchart LR
    A["私有故障语料<br/>(1,491 条 JSONL + 知识图谱)"] --> B["Stage 1A: 结构化 IE 切分<br/>train 1,267 / val 75 / test 149"]
    A --> C["Stage 1B: Teacher 蒸馏<br/>(SiliconFlow Qwen3-32B + 4 个 MCP 工具)"]
    C --> D["Rejection Sampling + 1:1 均衡采样<br/>-> 1,267 条 Agent 轨迹"]
    B --> E["防数据泄露校验<br/>(0 题/实体交集)"]
    D --> E
    E --> F["LLaMA-Factory Qwen3-4B QLoRA<br/>(4-bit NF4 + paged_adamw_8bit)"]
    F --> G["vLLM 私有化推理服务<br/>(AWQ 4-bit + Dynamic LoRA + Prefix Caching)"]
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

### 2.2 Agent 工具调用轨迹蒸馏与 1:1 均衡采样（`scripts/distill_agent_trajectories.py` & `scripts/build_balanced_agent_dataset.py`）
- 仅基于 `ie_train` 语料与图谱三元组构建 5 大类候选问题，基于 4 个标准 MCP 故障诊断工具定义（`query_device_faults`、`query_fault_devices`、`verify_fault_relation`、`search_fault_cases`），调用云端 Teacher API（SiliconFlow `Qwen/Qwen3-32B`）合成多轮推理轨迹，并对半真半假核验与库外拒答做定向强化蒸馏。
- **Rejection Sampling 5 重过滤**：
  1. 工具调用参数必须为合法 JSON 且执行无报错；
  2. `false_premise`（半真半假核验）必须同时调用 `verify_fault_relation` 核验并调用 `query_device_faults` 补充真实故障；
  3. `out_of_scope`（库外负样本）必须检索后按标准拒答句式明确拒答；
  4. `single_hop / reverse_lookup / fuzzy_colloquial` 必须命中真实目标实体且不误拒答；
  5. 使用 `Qwen3-4B` Tokenizer 校验总长度 `<= 1,350 tokens`（适配 `cutoff_len: 1408`）。
- **1:1 分层均衡采样**：从清洗池分层采样/过采样至 **1,267 条**（`single_hop: 300`、`reverse_lookup: 267`、`false_premise: 250`、`out_of_scope: 250`、`fuzzy_colloquial: 200`），与 `ie_train.json`（1,267 条）保持严格 **1:1 配比**，避免纯抽取样本压制工具调用能力。
- **样本重叠检查（`scripts/check_leakage.py`）**：已验证 `ie_train` 与 `ie_test` 无样本重合，且 `agent_distill_balanced.json`（1,267 条）与 `eval_set.json`（40 题）零题目交集。

---

## 3. 实验结果（RTX 4060 Laptop 8GB 实测）

### 表 1：结构化信息抽取测试集对比（`ie_test.json`，149 条）

| 实验 / 模型方案 | JSON 格式合法率 | Precision | Recall | Micro-F1 | 平均耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B-AWQ`（原生基座，Exp 0） | 83.22% | 0.00% | 0.00% | 0.00% | 3.430s |
| `Qwen3-4B + QLoRA`（纯抽取，Exp 1） | **97.32%** | **58.96%** | 42.00% | 49.06% | **1.295s** |
| `Qwen3-4B + QLoRA`（1:1 联合蒸馏，Exp 2） | 95.97% | 58.63% | **42.81%** | **49.49%** | 1.431s |

> 零样本基座无法对齐领域三元组关系定义与实体边界（F1 = 0%）；经 QLoRA 微调后 JSON 合法率由 83.22% 提升至 **97.32%**，1:1 联合微调的 Micro-F1 达到 **49.49%**（甚至略高于纯抽取的 49.06%），推理耗时降低 **58% ~ 62%**。

### 表 2：40 题 5 大类端到端 Agent 评测 + vLLM 推理性能

| 实验 / 模型方案 | 综合准确率 | 可答准确率 | 库外拒答率 | 工具调用成功率 | 平均耗时 | 显存占用（含 KV Cache） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B-AWQ`（原生基座 + vLLM，Exp 0） | 65.0% | 75.0% | 25.0% | **100.0%** | 1.895s | ~5.35 GB |
| `Qwen3-4B + QLoRA`（纯抽取，Exp 1） | 52.5% | 56.25% | 37.5% | 95.0% | **1.283s** | ~5.35 GB |
| `Qwen3-4B + QLoRA`（1:1 联合蒸馏，Exp 2） | **80.0%** | **84.38%** | **62.5%** | **100.0%** | 2.020s | ~5.35 GB |
| `Qwen3-8B`（云端 API 标杆参照） | **92.5%** | — | **100.0%** | **100.0%** | 5.723s | 云端 |

**5 大类细分准确率对比**：
- **Exp 0（Base）**：`single_hop` 75.0% | `reverse_lookup` 100.0% | `fuzzy_colloquial` 60.0% | `false_premise` 40.0% | `out_of_scope` 25.0%
- **Exp 1（Pure IE）**：`single_hop` 41.7% | `reverse_lookup` 100.0% | `fuzzy_colloquial` 60.0% | `false_premise` 0.0% | `out_of_scope` 37.5%
- **Exp 2（1:1 Joint）**：`single_hop` **91.7%** | `reverse_lookup` **100.0%** | `fuzzy_colloquial` **80.0%** | `false_premise` **40.0%** | `out_of_scope` **62.5%**

### 表 3：vLLM `--enable-prefix-caching` 加速对比（`fault-agent`，8 条共享系统提示和工具定义的请求）

| 推理配置 | 预热首块 | 平均首块延迟 | 平均总延迟 | 首块提速 |
| :--- | :---: | :---: | :---: | :---: |
| Prefix Caching **OFF** | 360.9 ms | 300.7 ms | 715.9 ms | 1.00× |
| Prefix Caching **ON** | **84.1 ms** | **50.4 ms** | **465.0 ms** | **5.97× (-83.2%)** |

**测量说明**　历史 [vllm_bench.json](eval/results/vllm_bench.json) 的 ttft 字段记录首个流式块，可能仅含角色信息。300.7 → 50.4 ms 是首块延迟降低 83.2%。新版脚本跳过空块，记录首个非空正文或工具名、参数片段的时间，单独写入 `eval/results/vllm_first_output.json`。这两个口径不能直接比较。

### 结果边界

- 单任务微调后，Agent 通过率从 65% 下降至 52.5%。这次对比不足以单独确定下降原因。
- 联合训练达到 80%，比基座提高 15 个百分点。错误前提题仍为 40%，值得单独分析。
- 云端 8B 模型仅供参照，网络环境与硬件不同。样本去重也不能排除语义相似的问题。

## 4. 目录结构

```text
qwen/
├── README.md                             # 项目文档与实测报告
├── configs/                              # LLaMA-Factory QLoRA 训练配置
│   ├── qwen3_4b_qlora_ie.yaml            # Exp 1：纯抽取微调
│   └── qwen3_4b_qlora_joint.yaml         # Exp 2：1:1 抽取 + Agent 轨迹联合微调
├── data/
│   ├── sample/                           # 脱敏示例数据
│   └── private/                          # 私有数据与衍生训练集
├── eval/                                 # 本地 MCP 评测夹具与评测脚本
│   ├── mcp_harness.py
│   ├── eval_ie.py
│   ├── eval_agent_e2e.py
│   ├── bench_vllm.py
│   └── results/                          # 聚合评测指标 JSON
└── scripts/                              # 数据工程与防泄露脚本
    ├── build_ie_dataset.py
    ├── distill_agent_trajectories.py
    ├── build_balanced_agent_dataset.py
    └── check_leakage.py
```

---

## 5. 完整实验步骤（需自备数据和环境）

请先核对各脚本输入路径、模型目录和训练配置。蒸馏步骤会调用外部模型，使用前须确认数据授权。不要提交原始数据、凭据、权重或逐题记录。

测量缓存对照时，分别在服务端关闭和启用 prefix caching，核对服务启动日志后再执行测量。`--mode` 仅标记结果，不改变服务端配置。通过 `--repeats 3` 可重复三轮，每次运行预热一次。

```bash
# 1. 构建结构化抽取数据集并注册 dataset_info.json
python scripts/build_ie_dataset.py

# 2. 蒸馏 Agent 轨迹（Rejection Sampling）并构建 1:1 均衡训练集 + 样本重叠检查
python scripts/distill_agent_trajectories.py
python scripts/build_balanced_agent_dataset.py
python scripts/check_leakage.py

# 3. QLoRA 训练（Exp 1 与 Exp 2）
llamafactory-cli train configs/qwen3_4b_qlora_ie.yaml
llamafactory-cli train configs/qwen3_4b_qlora_joint.yaml

# 4. 启动 vLLM（AWQ 4-bit + 动态挂载多 LoRA + Prefix Caching）
vllm serve ./models/Qwen3-4B-AWQ \
  --served-model-name qwen3-4b-base \
  --enable-lora \
  --lora-modules fault-ie=outputs/qwen3_4b_qlora_ie fault-agent=outputs/qwen3_4b_qlora_joint \
  --max-lora-rank 16 \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.78 \
  --max-model-len 4096 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --port 8000

# 5. 运行全量评测与 Prefix Caching 基准
python eval/eval_ie.py --model fault-agent --label exp2_joint_qlora
python eval/eval_agent_e2e.py --model fault-agent --label exp2_joint_qlora
python eval/bench_vllm.py --model fault-agent --mode prefix_caching_on
```

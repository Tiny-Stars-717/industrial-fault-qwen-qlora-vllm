# 面向信息抽取与 Agent 工具调用的 Qwen3-4B 蒸馏、QLoRA 微调与 vLLM 部署

本项目在 Ubuntu 和 **单卡 8GB 显存（RTX 4060 Laptop）** 环境下完成了 Qwen3-4B 的训练与部署实验：从**结构化信息抽取（IE）数据构造**、**Teacher 模型多轮工具调用轨迹蒸馏与 Rejection Sampling 清洗**、**1:1 均衡配比下的 QLoRA 联合微调与消融实验**，到 **vLLM（4-bit AWQ + Dynamic LoRA + Prefix Caching）私有化部署**，并在 40 题 5 大类端到端 Agent 评测集上验证模型表现。

---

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

### 表 3：vLLM `--enable-prefix-caching` 加速对比（`fault-agent`，8 条共享前缀的请求）

| 推理配置 | 预热首块延迟 | 稳态平均首块延迟 | 平均总延迟 | 首块提速 |
| :--- | :---: | :---: | :---: | :---: |
| Prefix Caching **OFF** | 360.9 ms | 300.7 ms | 715.9 ms | 1.00× |
| Prefix Caching **ON** | **84.1 ms** | **50.4 ms** | **465.0 ms** | **5.97× (-83.2%)** |

> 历史记录中的 TTFT 指从请求发出到收到首个流式数据块的时间，该块可能仅含角色信息。新版脚本测量从请求发出到收到首段正文或工具调用内容的时间，结果另存为 `vllm_first_output.json`。缓存开关在服务端设置，`--mode` 仅标记实验组。

### 核心消融发现
1. **纯 IE 微调后工具调用任务表现下降**：Exp 1 仅训抽取后，端到端综合准确率从 65.0% 跌至 **52.5%**（`single_hop` 从 75.0% 跌至 41.7%，`false_premise` 跌至 0%）。
2. **1:1 联合微调提升综合通过率**：Exp 2 将综合准确率拉升至 **80.0%**（**较 Base 提高 15 个百分点，较 Pure IE 提高 27.5 个百分点**），工具调用成功率保持 **100.0%**，库外拒答率提升 **2.5×**（25.0% → 62.5%），同时端到端延迟仅 **2.02s**（较云端 `Qwen3-8B` API 提速 **2.83×**）。

---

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

## 5. 快速复现指南

运行 `python eval/report.py` 可从公开汇总文件生成对照表，无需 GPU。下列完整实验需自行准备获授权的数据、模型和运行环境。蒸馏步骤会调用外部模型，请提前确认数据授权。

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

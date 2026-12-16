# Qwen3-4B 垂直领域小模型蒸馏、QLoRA 微调与 vLLM 部署完整计划书（全 Ubuntu 版）

> 本文档为**全程原生 Ubuntu 执行**的独立工作指南。切换至 Ubuntu 后，先将 Windows D 盘的两个项目一次性拷贝到 Ubuntu 原生分区（`~/projects/`），即可从头到尾一条龙完成环境配置、数据合成、QLoRA 训练、消融/DPO、vLLM 部署及 `MCPAgent` 端到端评测闭环。

---

## 1. 项目定位与简历目标

- **项目名称**：面向工业故障诊断与 Agent 工具调用的 Qwen3-4B 小模型蒸馏、QLoRA 微调与 vLLM 推理部署
- **简历定位**：
  - **大模型算法岗**：排第 1 位（突出数据合成、Rejection Sampling、QLoRA/DPO 微调与消融实验），与 `MCPAgent`（第 2 位）形成“离线训练优化 + 在线 Agent 评测”闭环。
  - **大模型应用 / Agent 岗**：`MCPAgent` 排第 1 位，本项目排第 2 位（突出小模型蒸馏替代云端 API 降本提速、vLLM 私有化部署），彻底替换旧版 `ChatGLM-6B + P-Tuning v2`。
- **核心量化目标**：
  1. **结构化抽取能力**：在工业故障抽取测试集上验证 `Qwen3-4B + QLoRA` 的实体/关系 F1 与 JSON 合法率（对标并超越旧版 `ChatGLM-6B` 92.3%）。
  2. **Agent 端到端闭环**：将微调后的本地 4B 模型接入 `MCPAgent` 40 题 5 大类私有评测集，使综合准确率逼近 `Qwen3-8B` 云端 API（92.5%），同时工具调用成功率与库外拒答率保持 100%。
  3. **推理性能指标**：通过 `vLLM`（4-bit 量化 + `--enable-lora` + `--enable-prefix-caching`）测出单卡 8GB 显存下的平均耗时（对比云端 8B 的 5.72s）、吞吐量及显存占用。

---

## 2. 硬件条件与全 Ubuntu 工作流规划

- **本地硬件**：NVIDIA GeForce RTX 4060 Laptop GPU（**8GB VRAM**）+ **16GB RAM**（原生 Ubuntu，零 WSL）。
- **全 Ubuntu 执行策略**：
  - **一次性拷贝到原生 ext4 分区**：不要直接在挂载的 Windows D 盘（NTFS 分区）上高频读写训练 checkpoint 和 ChromaDB 索引（IO 较慢且易遇到权限/软链接问题）。将 `qwen` 与 `MCPAgent` 拷贝到 `~/projects/qwen` 与 `~/projects/MCPAgent` 后再全程运行，完成后推 GitHub 或拷回 D 盘备份。
  - **三套独立 Conda 环境隔离**：`llamafactory`（数据处理 + 训练）、`vllm`（推理服务）、`mcpagent`（端到端评测），彻底避免依赖冲突。
- **Ubuntu 存储空间估算**：
  - Conda + PyTorch + CUDA + LLaMA-Factory + vLLM + MCPAgent 依赖：约 **14 ~ 18 GB**
  - `Qwen/Qwen3-4B` BF16 基座权重：约 **8 GB**
  - `Qwen3-4B-AWQ`（或 4-bit 量化推理基座，可选）：约 **2.8 GB**
  - LoRA Checkpoints（含多组消融/DPO）：约 **1 ~ 2 GB**
  - 缓存与训练日志：约 **3 ~ 5 GB**
  - **总计**：最低 **28 ~ 33 GB**，建议预留 **40 ~ 50 GB**（若采用 `vLLM` 加载 4-bit 基座 + `--enable-lora` 动态挂载，可省去 ~8 GB 的 BF16 权重 Merge 空间，并避免 16GB 内存爆内存）。

---

## 3. 当前工作区结构与数据红线

当前工作区原型位于 Windows `D:\aworkdata\chengdian\xiangmu\qwen`，拷贝到 Ubuntu 后位于 `~/projects/qwen`：

```text
qwen/
├── .gitignore                 # 已屏蔽 data/private/、.env、outputs/ 及 *.safetensors/*.gguf 等大文件
├── PLAN.md                    # 本执行计划书
├── configs/                   # 存放 LLaMA-Factory 的 SFT / 消融 / DPO YAML 配置
├── data/
│   ├── private/               # 私有数据（不上传 GitHub）
│   │   ├── train.json         # 1,491 条 JSONL，字段：ID, text, spo_list (h, t, relation)
│   │   ├── triples.json       # 知识图谱三元组
│   │   └── eval_set.json      # 40 题 5 大类端到端评测集
│   └── sample/                # 脱敏示例数据（可随代码公开）
│       ├── sample_cases.json
│       ├── sample_triples.json
│       └── sample_eval.json
├── eval/                      # 抽取 F1 评测脚本与实验对比汇总表
├── outputs/                   # 训练输出、LoRA adapter 权重与日志（不上传 GitHub）
├── reference/
│   └── convert_for_glm.py     # 旧版 ChatGLM 转换脚本参考
└── scripts/                   # 数据切分、Teacher 轨迹合成、Rejection Sampling 清洗脚本
```

### 两条绝对红线
1. **防数据泄露红线**：`data/private/eval_set.json` 中的 40 道评测题及对应问题实体，**严禁**出现在任何训练集（抽取 SFT、Agent 轨迹蒸馏、DPO）中；构造完训练集后必须运行脚本做严格去重与实体/问题交集检查。
2. **数据合规与仓库红线**：严禁将 `data/private/`、`.env`、`outputs/` 及权重文件提交至 GitHub。

---

## 4. 阶段一（Ubuntu 侧，约 0.5 天）：构建高质量 SFT 与蒸馏数据集

### 任务 1A：结构化信息抽取数据集（`scripts/build_ie_dataset.py`）
1. 读取 `data/private/train.json`（1,491 条），固定随机种子按 **85% / 5% / 10%** 切分为：
   - `ie_train.json`（~1,267 条）
   - `ie_val.json`（~75 条）
   - `ie_test.json`（~149 条，严格留作评测，不参与训练）
2. 将抽取目标升级为**标准 JSON 格式**（替代旧版分号拼接字符串），输出 `LLaMA-Factory` 的 Alpaca 格式（`instruction`、`input`、`output`），例如：
   ```json
   {
     "instruction": "请从以下汽车故障文本中抽取所有故障三元组（头实体、关系、尾实体），以标准 JSON 数组输出。",
     "input": "62号汽车故障报告综合情况:故障现象:加速后，丢开油门，发动机熄火。",
     "output": "[{\"head\": \"发动机\", \"relation\": \"部件故障\", \"tail\": \"熄火\"}]"
   }
   ```

### 任务 1B：Agent Tool Calling 与拒答轨迹蒸馏（`scripts/distill_agent_trajectories.py`）
1. **构造问题集**：仅从 `ie_train.json` 对应的故障语料和 `triples.json` 中抽样构造 **5 类问题**（单跳正向、反向排查、模糊口语、半真半假核验、**库外拒答负样本**），并与 `eval_set.json` 做严格去重隔离。
2. **Teacher 模型合成**：调用强模型 API（如 `Qwen3-32B` / `DeepSeek`），接入 `MCPAgent` 的 4 个工具定义：
   - `search_fault_cases`
   - `query_device_faults`
   - `query_fault_devices`
   - `verify_fault_relation`
3. **Rejection Sampling（拒绝采样）清洗**：
   - 过滤掉工具调用 JSON 格式非法的样本；
   - 过滤掉工具实际执行报错或未调用必要工具（如半真半假题未调用 `verify_fault_relation`）的样本；
   - 过滤掉最终答案与真实三元组/拒答要求不符的样本；
   - 控制单条多轮对话总长度 **≤ 1,400 token**（确保在 `cutoff_len: 1536` 下不被截断）。
4. **产出规模**：清洗后保留 **500 ~ 800 条** 高质量 ShareGPT / OpenAI `tools` 格式轨迹（`agent_distill_train.json`），并在 `data/private/dataset_info.json` 中注册，供 `LLaMA-Factory` 直接读取。

---

## 5. 阶段二（Ubuntu 侧，前置准备约 0.5 天）：拷贝项目、配环境与下载模型

> **重要**：为了彻底避免训练（`LLaMA-Factory`）、推理（`vLLM`）和评测（`MCPAgent`）之间的 PyTorch / CUDA / Transformers 版本冲突，**强烈建议建立三个独立的 Conda 环境**。

### Step 5.1 检查硬件、磁盘并拷贝项目到原生分区
```bash
nvidia-smi                  # 确认驱动与 CUDA 可用（8GB 显存）
df -h                       # 确认 Ubuntu 分区剩余空间 >= 35GB（建议 40-50GB）
free -h                     # 确认 16GB 内存，建议开启 16GB swap 防加载尖峰

# 从已挂载的 Windows D 盘一次性拷贝到 Ubuntu 原生分区（示例挂载点 /mnt/d，按实际路径调整）
mkdir -p ~/projects
cp -r /mnt/d/aworkdata/chengdian/xiangmu/qwen ~/projects/qwen
cp -r /mnt/d/aworkdata/chengdian/xiangmu/MCPAgent ~/projects/MCPAgent

export QWEN_WORK=~/projects/qwen
export MCP_WORK=~/projects/MCPAgent
ls -la $QWEN_WORK/data/private
```

### Step 5.2 安装训练与数据处理环境（`conda: llamafactory`）
```bash
conda create -n llamafactory python=3.11 -y
conda activate llamafactory

# 克隆并安装 LLaMA-Factory
cd ~/projects
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics,bitsandbytes,modelscope]"
```

### Step 5.3 安装推理环境（`conda: vllm`）
```bash
conda create -n vllm python=3.11 -y
conda activate vllm
pip install vllm modelscope
```

### Step 5.4 安装评测环境（`conda: mcpagent`）
```bash
conda create -n mcpagent python=3.11 -y
conda activate mcpagent
cd $MCP_WORK
pip install -r requirements.txt
```

### Step 5.5 下载模型权重（ModelScope 国内源）
```bash
conda activate llamafactory
mkdir -p ~/models

# 1. 下载 BF16 基座用于 QLoRA 训练（约 8GB）
modelscope download --model Qwen/Qwen3-4B --local_dir ~/models/Qwen3-4B

# 2. 下载 AWQ 4-bit 量化版用于 vLLM 8GB 显存动态挂载 LoRA 推理（约 2.8GB）
# 若 ModelScope 仓库名为 Qwen/Qwen3-4B-AWQ，可直接拉取；若无则可用 bitsandbytes/GPTQ 或在本地量化
modelscope download --model Qwen/Qwen3-4B-AWQ --local_dir ~/models/Qwen3-4B-AWQ
```

---

## 6. 阶段三（Ubuntu 侧，约 0.5~1 天）：QLoRA 微调、消融实验与可选 DPO

### Step 3.1 RTX 4060 8GB 保命 YAML 核心参数模板
在 `$QWEN_WORK/configs/qwen3_4b_qlora_sft.yaml` 中使用以下经过 8GB 显存安全校验的参数（显存占用约 **6.5 ~ 7.5 GB**）：

```yaml
### model
model_name_or_path: /home/<user>/models/Qwen3-4B
quantization_bit: 4
quantization_method: bitsandbytes  # NF4 + double_quant

### method
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 8
lora_alpha: 16
lora_dropout: 0.05
lora_target: all

### dataset
dataset_dir: /home/<user>/projects/qwen/data/private
dataset: ie_train,agent_distill_train
template: qwen3
cutoff_len: 1536
preprocessing_num_workers: 4

### output
output_dir: /home/<user>/projects/qwen/outputs/qwen3_4b_qlora_joint
logging_steps: 10
save_steps: 100
plot_loss: true
overwrite_output_dir: true

### train
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 1.0e-4
num_train_epochs: 3.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
gradient_checkpointing: true
optim: paged_adamw_8bit
ddp_timeout: 180000000
```

### Step 3.2 实验与消融矩阵（面试核心素材）
按以下 4 组实验依次运行（每组在 4060 上预计 20~50 分钟）：

| 实验编号 | 实验配置 | 目的 |
| :--- | :--- | :--- |
| **Exp 0** | `Qwen3-4B` 原生基座（零微调） | 建立 4B 下限基线，暴露其在 JSON 抽取、Tool Calling、半真半假核验与拒答上的短板 |
| **Exp 1** | **纯抽取 QLoRA**（仅 `ie_train`，`r=8`） | 验证结构化信息抽取 F1 提升（对标旧版 ChatGLM-6B 92.3%），同时观察仅训抽取是否会损害 Agent 通用对话/工具能力 |
| **Exp 2** | **联合蒸馏 QLoRA**（`ie_train` + `agent_distill_train`，`r=8`；可选对比 `r=16`） | 主实验：同时拉高结构化抽取与 Agent 工具调用、防幻觉拒答能力 |
| **Exp 3** *(可选)* | **轻量 QLoRA DPO**（基于 Exp 2） | 收集 Exp 2 在训练集上的错题/幻觉轨迹作为 `rejected`，正确轨迹作为 `chosen`，跑 1~2 epoch DPO 对齐，进一步压低幻觉率 |

启动训练命令示例：
```bash
conda activate llamafactory
llamafactory-cli train $QWEN_WORK/configs/qwen3_4b_qlora_joint.yaml
```

---

## 7. 阶段四（Ubuntu 侧，约 0.5 天）：`vLLM` 部署与端到端评测闭环

### Step 4.1 8GB 显存 `vLLM` 启动命令（4-bit 基座 + 动态挂载 LoRA + Prefix Caching）
使用 `--enable-lora` 动态挂载训练好的 LoRA adapter，既能避免 16GB 内存下合并 BF16 权重 OOM，又能直接在推理时切换不同实验的 adapter：

```bash
conda activate vllm
vllm serve ~/models/Qwen3-4B-AWQ \
  --served-model-name qwen3-4b-base \
  --enable-lora \
  --lora-modules fault-agent=$QWEN_WORK/outputs/qwen3_4b_qlora_joint \
  --max-lora-rank 16 \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.85 \
  --max-model-len 4096 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --port 8000
```
*(注：若无 `Qwen3-4B-AWQ` 现成权重，可在 `vllm serve ~/models/Qwen3-4B` 中加 `--quantization bitsandbytes --load-format bitsandbytes` 以 4-bit 载入，同样适配 8GB 显存。)*

### Step 4.2 对接 `MCPAgent` 跑端到端评测
在另一终端进入 `MCPAgent` 目录，修改 `.env` 中的模型配置指向本地 `vLLM`：
```env
LLM_BASE_URL=http://localhost:8000/v1
LLM_API_KEY=EMPTY
LLM_MODEL=fault-agent          # 测基线时改为 qwen3-4b-base
DATA_MODE=private
```
运行 `MCPAgent` 自动化评测脚本：
```bash
conda activate mcpagent
cd $MCP_WORK
python -m src.eval.evaluator
```

### Step 4.3 必须收集并写入简历的两张核心评测表

**表 1：结构化信息抽取测试集对比（`ie_test.json`，~149 条）**

| 模型方案 | 实体/关系 F1 | JSON 格式合法率 | 备注 |
| :--- | :---: | :---: | :--- |
| `ChatGLM-6B + P-Tuning v2`（历史基线） | 92.3% | — | 旧版方案参照 |
| `Qwen3-4B`（原生基座） | 待测 | 待测 | Exp 0 |
| `Qwen3-4B + QLoRA`（纯抽取 / 联合蒸馏） | 待测 | 待测 | Exp 1 / Exp 2 |

**表 2：`MCPAgent` 40 题 5 大类端到端对比 + `vLLM` 推理性能**

| 模型方案 | 综合准确率 | 半真半假核验 | 库外拒答率 | 工具调用成功率 | 平均耗时 | 显存占用 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B`（原生基座 + vLLM） | 待测 | 待测 | 待测 | 待测 | 待测 | ~3.5 GB |
| `Qwen3-4B + QLoRA`（联合蒸馏 + vLLM） | 待测 | 待测 | 待测 | 待测 | 待测 | ~3.6 GB |
| `Qwen3-4B + QLoRA + DPO` *(可选)* | 待测 | 待测 | 待测 | 待测 | 待测 | ~3.6 GB |
| `Qwen3-8B`（云端 API 标杆） | **92.5%** | **80.0%** | **100.0%** | **100.0%** | 5.723s | 云端 |

*(加分项：顺手对比 `vLLM` 开启与关闭 `--enable-prefix-caching` 在多轮 Agent 请求下的 TTFT 首字延迟与吞吐提升。)*

---

## 8. 阶段五：GitHub 双仓库联动与面试八股自查清单

### 仓库联动规范
1. **本项目仓库（`qwen`）**：只上传 `README.md`、`PLAN.md`、`scripts/`、`configs/`、`eval/`、`data/sample/`；在 `README.md` 中完整展示数据合成管线、消融实验表与 `vLLM` 性能对比，并附 `MCPAgent` 仓库链接。
2. **`MCPAgent` 仓库**：在 `README.md` 的对比表中补充一行本地 `Qwen3-4B-QLoRA (vLLM)` 实测成绩，并附本项目仓库链接。

### 面试高频拷打自查清单（做完本项目后必须能流利回答）
- **LoRA 与 QLoRA 原理**：低秩分解 $W_0 + \Delta W = W_0 + BA$ 为什么省显存？QLoRA 的三大核心技术（4-bit NF4 正态分位量化、Double Quantization 双重量化、Paged Optimizer 分页优化器）是什么？为什么 8GB 显存能训 4B？
- **P-Tuning v2 vs LoRA**：为什么现在工业界淘汰了 `P-Tuning v2` 改用 `LoRA`？（Prefix 占用上下文长度、推理有额外开销；LoRA 权重可无损 Merge 回主干实现推理零额外延迟）。
- **数据工程与防泄露**：Teacher 轨迹蒸馏怎么做 Rejection Sampling 过滤低质量轨迹？如何保证测试集零泄露？为什么加入“库外拒答负样本”和“半真半假核验样本”？
- **DPO 原理** *(若做了 Exp 3)*：DPO 如何绕过 Reward Model 直接通过闭式目标优化策略模型？`chosen / rejected` 样本如何构造？
- **vLLM 加速原理**：PagedAttention 如何解决 KV Cache 显存碎片问题？Prefix Caching 为什么对多轮 Agent（固定 System Prompt + Tool Schema）特别有效？

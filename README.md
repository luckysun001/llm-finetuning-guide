<div align="center">

# 🧠 LLM 微调完整指南

**从零到一，大模型微调全流程最佳实践。**<br/>
数据准备 · LoRA/QLoRA · 模型训练 · 评估

<p>
<a href="https://github.com/luckysun001/llm-finetuning-guide/actions/workflows/ci.yml"><img src="https://github.com/luckysun001/llm-finetuning-guide/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
<a href="#"><img src="https://img.shields.io/badge/Status-Beta-F97316?style=for-the-badge" alt="Status"></a>
<a href="#"><img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"></a>
<a href="#"><img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"></a>
</p>

<p>
<a href="#-核心能力"><kbd> &nbsp; ✨ 核心能力 &nbsp; </kbd></a>
<a href="#-微调方法"><kbd> &nbsp; 🎛️ 微调方法 &nbsp; </kbd></a>
<a href="#-快速开始"><kbd> &nbsp; 🚀 快速开始 &nbsp; </kbd></a>
</p>

</div>

---

## 💡 项目背景

大模型微调的痛点：

- **技术栈复杂**：涉及 PyTorch、HuggingFace、PEFT、LoRA、QLoRA 等 10+ 个库
- **坑太多**：显存不足、收敛慢、灾难性遗忘、过拟合、效果不达标
- **最佳实践分散**：没有统一的标准流程，每个人都有自己的一套
- **复现困难**：同样的数据同样的代码，换个环境结果就不一样

**本项目**：把 LLM 微调的完整流程标准化，封装成傻瓜式的工具，附带最佳实践和踩坑指南。

---

## ✨ 核心能力

### 🎛️ 微调方法

| 方法 | 状态 | 显存需求 | 说明 |
|---|---|---|---|
| **LoRA** | ✅ 已实现 | ~15% 全参 | 低秩适配，通用场景首选 |
| **QLoRA** | ✅ 已实现 | ~5% 全参 | 4-bit 量化 + LoRA，显存受限场景 |
| **全参指令微调** | ✅ 已实现 | 100% | 全参数微调示例 |
| **AdaLoRA** | ✅ 配置已支持 | ~10% 全参 | 自适应秩分配（训练中动态裁剪奇异值） |
| **IA³** | ✅ 配置已支持 | ~1% 全参 | 逐通道缩放向量，极轻量 |
| **DPO** | ✅ 已实现 | 同 LoRA + 参考模型前向 | 直接偏好优化，不需要奖励模型 |
| **ORPO** | ✅ 已实现 | 同 LoRA | 几率比偏好优化，不需要参考模型 |

AdaLoRA / IA³ 由 `methods/adapters.py` 生成对应的 PEFT 配置（`AdaLoraConfig` / `IA3Config`），
可直接在 `LoRAFinetuner` 中复用：

```python
from llm_finetuning import Config, FinetuningMethod, build_peft_config_dict

config = Config("Qwen/Qwen2.5-7B-Instruct", finetuning_method=FinetuningMethod.ADALORA)
print(build_peft_config_dict(config))   # 不装 peft 也能查看配置字典
```

> 两者只有配置工厂，没有独立的 Trainer 子类——`peft` 的 `get_peft_model` 对这两种配置同样适用。

### 🎯 偏好对齐（DPO / ORPO）

SFT 只告诉模型"正确答案是什么"，偏好对齐额外告诉它"两个都能用的回答里哪个更好"。
数据格式见 [`datasets/README.md`](datasets/README.md)，每行一条：

```json
{"prompt": "贷款审批被拒后怎么回复客户", "chosen": "说明依据并给出补救路径", "rejected": "直接说不批"}
```

```python
from llm_finetuning import Config, FinetuningMethod
from llm_finetuning.methods import load_preference_pairs, PreferenceFinetuner

pairs = load_preference_pairs("datasets/preferences.jsonl")  # 格式问题一次全部报出

config = Config("Qwen/Qwen2.5-7B-Instruct", finetuning_method=FinetuningMethod.DPO)
print(config.preference.beta)         # 0.1，KL 惩罚 / OR 项权重
print(config.training.learning_rate)  # 5e-7，偏好对齐不能用 SFT 的学习率

finetuner = PreferenceFinetuner(config)
finetuner.load_model_and_tokenizer()
finetuner.apply_lora()
finetuner.train(pairs)
finetuner.save_model()
```

几点说明：

- 训练器由 TRL 提供（`DPOTrainer` / `ORPOTrainer`），按需导入。**ORPOTrainer 是 TRL 0.8
  才加入的**，因此 `pyproject.toml` 的 `trl` 约束已提到 `>=0.8,<1`；装了老版本会收到
  明确的版本提示，而不是一个莫名其妙的 `ImportError`。
- DPO / ORPO 的损失与偏好准确率有纯 Python 实现（`dpo_loss` / `orpo_total_loss` /
  `preference_accuracy`），无 GPU、无 trl 也能验证数学与数据格式。
- 偏好数据必须保留 `prompt/chosen/rejected` 三列原样交给 TRL；引擎对这两种方法会
  跳过 SFT 的分词步骤，否则三列被压成 `input_ids` 后就没有偏好信号了。
- 偏好对齐后**不用困惑度评估**：它优化的是相对偏好而非似然，困惑度没有可比性，
  请用 `preference_accuracy`。`run_full_pipeline` 会明确跳过并在返回值里标注
  `evaluation_skipped=True`，不编造指标。
- P-Tuning / Prefix Tuning / Prompt Tuning 已从 `FinetuningMethod` 移除：此前声明了
  三个枚举却直接 `raise ValueError`，需要这几类方法请直接用 peft 原生 API。

### 📊 评估体系

- **困惑度 (Perplexity)** — 语言模型质量评估（已实现）
- **偏好准确率 (Preference Accuracy)** — chosen 奖励高于 rejected 的比例（已实现）
- **自定义指标** — 支持扩展评估逻辑（已实现）

### 📦 模型导出（`export/`）

- **safetensors** — HuggingFace 标准权重（含 tokenizer），可被 vLLM / TGI 直接加载
- **ONNX** — 导出计算图，便于 ONNX Runtime / TensorRT 推理
- **GGUF** — 先落盘 HF 权重，再给出可直接执行的 `llama.cpp` 转换命令（Ollama 可用）
- **量化** — fp16 / bf16 / int8 / int4，并提供导出体积估算

重型依赖（torch / onnx / bitsandbytes）全部**函数内按需导入**，
只做配置与规划时无需安装；缺失时会给出明确的安装命令。

### 🚀 模型部署（`deploy/`）

- **FastAPI 服务**：`GET /health`、`GET /v1/info`、`POST /v1/generate`
- **双推理后端**：`transformers`（依赖少，本地验证）与 `vllm`（高吞吐，生产）
- 生成参数（max_new_tokens / temperature / top_p）可在请求级别覆盖

### 🧹 数据清洗（`data/cleaner.py`）

- 空样本与缺字段剔除、全角/空白归一化、精确去重与模糊去重（忽略标点差异）
- 长度过滤与分布统计，输出可读的清洗报告

### 🔍 超参数搜索（`tuning/`）

不引入 optuna / ray，纯标准库实现 **网格搜索与随机搜索**：

- 参数空间支持 `categorical` / `uniform` / `loguniform` / `int` / `int_log` 五种类型，
  学习率这类跨数量级的参数用对数区间采样更有效
- 目标函数由调用方提供（`objective(params) -> float`），因此既能接真实训练，
  也能接任何代理指标——这让搜索模块在没有 GPU 的 CI 中也能被完整测试
- 单次试验失败会被记录并继续（不中断整轮搜索），结果可导出 CSV / JSON
- `apply_params()` 把最优参数写回 `Config`，支持 `lora.r` 这类点号路径
- **网格搜索在预算不足时做均匀抽样**，而不是按字典序截断——后者会把后面的维度锁死在首个取值上
- 组合数超过 20000 时自动退化为不重复随机采样，避免笛卡尔积爆炸

```python
from llm_finetuning.tuning import HyperparameterSearcher, default_lora_space, apply_params

searcher = HyperparameterSearcher(default_lora_space(), objective, direction="minimize", seed=42)
result = searcher.random_search(n_trials=20)
apply_params(config, result.best_params)
```

完整示例见 [`examples/04_hyperparameter_search.py`](examples/04_hyperparameter_search.py)。

### 📓 Jupyter 教程

`notebooks/` 下 5 篇教程，从零基础到上线，循序渐进：

| 教程 | 内容 | 是否需要 GPU |
|---|---|---|
| [01_quickstart](notebooks/01_quickstart.ipynb) | 环境自检 → 配置 → 数据 → 训练全流程 | 训练环节需要 |
| [02_lora_qlora](notebooks/02_lora_qlora.ipynb) | LoRA / QLoRA / AdaLoRA / IA³ 选型与显存估算 | 否 |
| [03_data_preparation](notebooks/03_data_preparation.ipynb) | 清洗、去重、长度分位数体检、划分落盘 | 否 |
| [04_evaluate_export_deploy](notebooks/04_evaluate_export_deploy.ipynb) | 评估、三格式导出、FastAPI 服务 | 仅加载模型时需要 |
| [05_hyperparameter_search](notebooks/05_hyperparameter_search.ipynb) | 搜索空间、网格 vs 随机、结果回写配置 | 否 |

> 教程里需要 GPU 的单元都会自动跳过并给出提示，不会中断阅读。
> CI 会对 notebooks 做静态校验（结构、语法、引用的 API 是否存在），避免教程腐化。

---

## 📁 项目结构

```text
llm-finetuning-guide/
├── pyproject.toml              # Poetry 项目配置
├── .gitignore
├── Makefile                    # 常用命令封装
├── README.md
├── LICENSE
│
├── llm_finetuning/             # 核心代码
│   ├── __init__.py
│   ├── config.py               # 配置管理（数据类序列化/反序列化）
│   ├── engine.py               # 训练引擎（SFTTrainer 封装）
│   │
│   ├── data/                   # 数据模块
│   │   ├── __init__.py
│   │   ├── processor.py        # 多格式数据加载 + 格式转换
│   │   └── cleaner.py          # 清洗、去重、长度统计
│   │
│   ├── methods/                # 微调方法
│   │   ├── __init__.py
│   │   ├── lora.py             # LoRA/QLoRA 训练器
│   │   ├── adapters.py         # PEFT 配置工厂（LoRA/QLoRA/AdaLoRA/IA³）
│   │   └── preference.py       # DPO/ORPO：偏好数据、损失、TRL 训练器
│   │
│   ├── tuning/                 # 超参数搜索（纯标准库）
│   │   ├── __init__.py
│   │   ├── search_space.py     # 参数空间（5 种参数类型）
│   │   └── searcher.py         # 网格/随机搜索 + 结果导出
│   │
│   ├── export/                 # 模型导出
│   │   ├── __init__.py
│   │   └── exporter.py         # safetensors / ONNX / GGUF + 量化
│   │
│   ├── deploy/                 # 模型部署
│   │   ├── __init__.py
│   │   ├── server.py           # FastAPI 服务 + transformers/vLLM 后端
│   │   └── __main__.py         # python -m llm_finetuning.deploy 入口
│   │
│   ├── evaluation/             # 评估模块
│   │   ├── __init__.py
│   │   └── evaluator.py        # 模型评估器
│   │
│   ├── visualization/          # 可视化
│   │   ├── __init__.py
│   │   └── plotter.py          # 训练曲线绘制
│   │
│   └── utils/
│       └── __init__.py
│
├── configs/                    # 示例配置（YAML）
│   ├── lora_qwen.yaml          # LoRA 微调示例
│   └── qlora_7b.yaml           # QLoRA 4-bit 示例（含导出配置）
│
├── datasets/                   # 数据集（*.jsonl 被 .gitignore 忽略）
│   └── README.md               # 数据格式说明 + 示例生成命令
│
├── examples/                   # 示例代码
│   ├── 01_lora_basics.py       # LoRA 基础微调
│   ├── 02_qlora_advanced.py    # QLoRA 进阶微调
│   ├── 03_full_instruction_tuning.py  # 全参指令微调
│   └── 04_hyperparameter_search.py    # 超参数搜索
│
├── scripts/                    # 命令行工具
│   ├── cli.py                  # 训练/评估/合并 CLI 入口
│   └── make_sample_data.py     # 生成示例指令数据
│
├── tests/                      # 单元测试
│   ├── __init__.py
│   ├── test_config.py          # 配置序列化测试
│   ├── test_data.py            # 数据加载测试
│   ├── test_processor.py       # 数据处理器测试
│   ├── test_cleaner.py         # 数据清洗与去重测试
│   ├── test_export.py          # 模型导出测试
│   ├── test_deploy.py          # 部署服务测试
│   ├── test_adapters.py        # AdaLoRA / IA³ 配置测试
│   ├── test_tuning.py          # 超参数搜索测试
│   └── test_notebooks.py       # 教程 notebooks 静态校验
│
└── notebooks/                  # Jupyter 教程
    ├── 01_quickstart.ipynb
    ├── 02_lora_qlora.ipynb
    ├── 03_data_preparation.ipynb
    ├── 04_evaluate_export_deploy.ipynb
    └── 05_hyperparameter_search.ipynb
```

> **注意**：README 之前版本声称的 `trainers/`（5 个文件）、`quickstart.py`、`requirements.txt`、`.env.example`、`assets/` 等目录和文件均不存在。实际功能以本文件结构为准。

---

## 🚀 快速开始

### 环境准备

```bash
# 推荐使用 Python 3.11+
python --version

# 安装依赖（需要 Poetry）
cd 04-production-apps/llm-finetuning-guide
poetry install

# 或安装最小依赖（仅核心训练功能）
poetry install --extras minimal

# 验证 PyTorch + CUDA
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### LoRA 微调示例

```python
from llm_finetuning.config import TrainingConfig
from llm_finetuning.engine import TrainingEngine
from llm_finetuning.data.processor import DataProcessor

# 1. 准备数据
processor = DataProcessor()
dataset = processor.load("data/my_data.jsonl")

# 2. 配置训练
config = TrainingConfig(
    model_name="Qwen/Qwen-7B-Chat",
    method="qlora",
    num_epochs=3,
    batch_size=4,
)

# 3. 开始训练
engine = TrainingEngine(config)
engine.train(dataset)
```

### 命令行使用

```bash
# 微调
python scripts/cli.py train \
    --model Qwen/Qwen-7B-Chat \
    --dataset data/my_data.jsonl \
    --method qlora \
    --epochs 3
```

### 数据清洗（训练前建议先跑一遍）

```python
from llm_finetuning.data.processor import DatasetLoader
from llm_finetuning.data.cleaner import DataCleaner, length_stats

records = DatasetLoader(DataConfig()).load_from_jsonl("data/my_data.jsonl")
print(length_stats(records))            # 先看长度分布，再定阈值

cleaner = DataCleaner(min_length=10, max_length=2048, fuzzy_dedup=True)
cleaned, report = cleaner.clean(records)
print(report.summary())
```

### 导出模型

```python
from llm_finetuning.export import ExportConfig, ModelExporter

exporter = ModelExporter(ExportConfig(output_dir="./exports", export_format="gguf"))
result = exporter.export(model, tokenizer)
print(result.to_dict())
# gguf 需要再用 llama.cpp 转换：print(result.follow_up_command)
```

### 部署为 HTTP 服务

```bash
pip install fastapi uvicorn        # transformers 后端
# 或 pip install vllm              # 高吞吐后端

python -m llm_finetuning.deploy --model-path ./checkpoints/qlora-7b --backend transformers
# 高吞吐后端：--backend vllm

# 等价的 Python 写法
python -c "
from llm_finetuning.deploy import DeployConfig, run_server
run_server(DeployConfig(model_path='./checkpoints/qlora-7b', backend='transformers'))
"
# curl -X POST localhost:8000/v1/generate -d '{\"prompt\": \"你好\", \"max_new_tokens\": 64}'
```

服务启动后提供 `GET /health`、`GET /v1/info`、`POST /v1/generate` 三个接口，
生成参数（`max_new_tokens` / `temperature` / `top_p`）可在请求级覆盖。

---

## 💻 显存需求参考

| 模型 | 全参微调 | LoRA | QLoRA 4-bit |
|---|---|---|---|
| 7B | ~90GB | ~12GB | ~4GB |
| 13B | ~180GB | ~20GB | ~8GB |
| 34B | ~400GB | ~50GB | ~20GB |
| 70B | ~800GB | ~100GB | ~40GB |

*注：实际显存取决于 batch size、序列长度、梯度累积等参数*

### 显存估算工具

不用手算，CLI 一行估算（基于权重/梯度/AdamW 状态/激活值的经验公式，零依赖、无需 GPU）：

```bash
# 用内置常见模型配置（llama-2-7b / llama-3-8b / qwen2-7b / qwen2-72b / chatglm3-6b / bloom-560m / gpt2）
python scripts/cli.py estimate-memory --model llama-2-7b --method qlora

# 手动指定模型规模
python scripts/cli.py estimate-memory --params-b 7 --layers 32 --hidden 4096 \
    --method full --precision fp32 --batch-size 4 --seq-len 2048

# 梯度检查点可显著降低激活值占用
python scripts/cli.py estimate-memory --model qwen2-7b --gradient-checkpointing
```

Python API：

```python
from llm_finetuning import estimate_memory

est = estimate_memory(params_b=7, method="qlora", batch_size=2, seq_len=1024)
print(est.total_gib, est.recommendation)
```

> 工具给出的是**量级参考**（含约 15% 碎片余量），实际显存受 Kernel 实现、序列打包、框架开销影响，请以实跑 `nvidia-smi` 为准。

---

## 🧪 运行测试

```bash
# 基础测试（不需要 GPU）
pytest tests/ -v
```

### 持续集成 (CI)

所有改动都经过 GitHub Actions 自动验证（`.github/workflows/ci.yml`）：

- **触发条件**：`push` 与 `pull_request` 均覆盖 `main` 与 `dev` 分支
- **运行环境**：Ubuntu，Python 3.11 / 3.12 双版本矩阵（`fail-fast: false`）
- **验证内容**：`poetry install --with dev` 后运行 `poetry run pytest`

> **依赖说明**：依赖由 Poetry 管理（`pyproject.toml`，`python = ">=3.11,<3.13"`）。当前仓库尚未提交 `poetry.lock`，如需完全可复现的构建，建议在本地 `poetry lock` 后一并提交。

---

## 📚 最佳实践

**数据准备**
- 高质量数据 > 大量数据
- 至少 1000 条高质量样本起步
- 对话数据保持格式一致

**训练配置**
- LoRA Rank：8-64 足够，不是越大越好
- 学习率：1e-4 ~ 5e-4 是黄金区间
- Epochs：2-5 轮足够，多了容易过拟合

**评估验证**
- 不要只看困惑度，一定要人工抽样检查
- 保留 10% 数据做 hold-out 测试集
- A/B 测试是黄金标准

---

## 🔗 相关项目

本仓库讲「**怎么把模型训出来**」。

如果你更关心「**不训练也能把大模型用起来**」，推荐作者的另一个开源项目：

> ### 📚 [开源 AI 实战指南（ai-education）](https://github.com/luckysun001/ai-education)
> 覆盖 8 大行业 + 7 大职业 + 无代码实战，全部是可直接复制使用的 Prompt 模板与工具选型建议。

想先把原理和代码搞懂，另见 [AI-Learning-Playground](https://github.com/luckysun001/AI-Learning-Playground)。

---

## 📝 开发计划

- [x] 实现 `export/` 模块（safetensors / ONNX / GGUF + 量化）
- [x] 实现 `deploy/` 模块（FastAPI 服务 + transformers/vLLM 后端）
- [x] 补充 `configs/` YAML 配置文件
- [x] 补充示例数据生成脚本与数据格式说明
- [x] 实现数据清洗/去重模块
- [x] 补充 Jupyter notebooks 教程（5 篇，CI 静态校验）
- [x] 超参数搜索（`tuning/` 模块 + `SearchSpace.from_dict` 简写构造）
- [x] 补充更多测试用例（导出/部署/清洗/适配器/搜索/教程校验，共 177 个）

---

## 📄 许可证

MIT License - 完全开源免费。

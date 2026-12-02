"""
LLM 微调学习项目
================

一个面向初学者的大模型微调开源学习项目，
包含多种微调方法（LoRA, QLoRA 等）、
数据处理、训练、评估、可视化的完整实现。

快速开始:
    >>> from llm_finetuning import Config, FinetuningEngine, quick_finetune

核心模块:
    - config: 配置管理
    - engine: 训练引擎
    - methods: 微调方法实现 (LoRA, QLoRA)
    - data: 数据处理
    - evaluation: 模型评估
    - visualization: 训练可视化

许可证: MIT
"""

__version__ = "1.0.0"
__author__ = "AI Learning Lab"
__license__ = "MIT"

# 核心配置
from llm_finetuning.config import (
    AdaLoRAConfig,
    Config,
    DataConfig,
    EvaluationConfig,
    FinetuningMethod,
    IA3Config,
    LoRAConfig,
    ModelType,
    QLoRAConfig,
    QuantizationLevel,
    TrainingConfig,
)

# 数据清洗
from llm_finetuning.data.cleaner import CleanReport, DataCleaner, deduplicate, length_stats

# 数据处理
from llm_finetuning.data.processor import (
    DataPreprocessor,
    DatasetLoader,
    DatasetSplitter,
    create_sample_instruction_dataset,
)

# 模型部署
from llm_finetuning.deploy.server import (
    DeployConfig,
    GenerationRequest,
    GenerationResponse,
    InferenceBackend,
    TransformersBackend,
    VLLMBackend,
    build_backend,
    create_app,
    run_server,
)

# 训练引擎
from llm_finetuning.engine import FinetuningEngine, TrainingCallback, quick_finetune

# 评估
from llm_finetuning.evaluation.evaluator import (
    ComparisonEvaluator,
    EvaluationResult,
    ModelEvaluator,
)

# 模型导出
from llm_finetuning.export.exporter import ExportConfig, ExportFormat, ExportResult, ModelExporter

# PEFT 适配器工厂（AdaLoRA / IA³）
from llm_finetuning.methods.adapters import (
    build_peft_config,
    build_peft_config_dict,
    get_method_defaults,
)

# 微调方法
from llm_finetuning.methods.lora import LoRAFinetuner, QLoRAFinetuner

# 超参数搜索
from llm_finetuning.tuning import (
    HyperparameterSearcher,
    Parameter,
    SearchResult,
    SearchSpace,
    Trial,
    apply_params,
    default_lora_space,
)

# 显存估算
from llm_finetuning.utils.memory_estimator import (
    MemoryEstimate,
    estimate_from_model,
    estimate_memory,
)

# 可视化
from llm_finetuning.visualization.plotter import TrainingVisualizer

__all__ = [
    # 显存估算
    "estimate_memory",
    "estimate_from_model",
    "MemoryEstimate",
    # 配置
    "Config",
    "FinetuningMethod",
    "QuantizationLevel",
    "ModelType",
    "LoRAConfig",
    "QLoRAConfig",
    "AdaLoRAConfig",
    "IA3Config",
    "TrainingConfig",
    "DataConfig",
    "EvaluationConfig",
    # 微调方法
    "LoRAFinetuner",
    "QLoRAFinetuner",
    "build_peft_config",
    "build_peft_config_dict",
    "get_method_defaults",
    # 数据处理
    "DatasetLoader",
    "DataPreprocessor",
    "DatasetSplitter",
    "create_sample_instruction_dataset",
    # 数据清洗
    "DataCleaner",
    "CleanReport",
    "deduplicate",
    "length_stats",
    # 模型导出
    "ExportConfig",
    "ExportFormat",
    "ExportResult",
    "ModelExporter",
    # 模型部署
    "DeployConfig",
    "GenerationRequest",
    "GenerationResponse",
    "InferenceBackend",
    "TransformersBackend",
    "VLLMBackend",
    "build_backend",
    "create_app",
    "run_server",
    # 评估
    "ModelEvaluator",
    "EvaluationResult",
    "ComparisonEvaluator",
    # 可视化
    "TrainingVisualizer",
    # 超参数搜索
    "Parameter",
    "SearchSpace",
    "HyperparameterSearcher",
    "SearchResult",
    "Trial",
    "apply_params",
    "default_lora_space",
    # 引擎
    "FinetuningEngine",
    "TrainingCallback",
    "quick_finetune",
]

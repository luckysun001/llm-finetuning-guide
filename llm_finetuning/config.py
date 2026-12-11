"""
大模型微调项目配置管理
"""

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class FinetuningMethod(str, Enum):
    """微调方法枚举

    只包含仓库真正跑得通的方法。P-Tuning / Prefix Tuning / Prompt Tuning 曾在此
    声明，但 ``build_peft_config_dict`` 对它们直接 ``raise ValueError``、引擎也
    没有对应训练路径——写着支持却一用就炸，属于配置说谎；已移除。需要这几类
    方法请直接使用 peft 原生 API。
    """

    FULL = "full"  # 全参数微调
    LORA = "lora"  # Low-Rank Adaptation
    QLORA = "qlora"  # Quantized LoRA (4-bit)
    ADALORA = "adalora"  # Adaptive LoRA
    IA3 = "ia3"  # Infused Adapter by Inhibiting and Amplifying Inner Activations
    DPO = "dpo"  # Direct Preference Optimization（偏好对齐）
    ORPO = "orpo"  # Odds Ratio Preference Optimization（偏好对齐）


class QuantizationLevel(str, Enum):
    """量化级别"""

    FP32 = "fp32"  # 32位浮点数
    FP16 = "fp16"  # 16位浮点数
    BF16 = "bf16"  # Brain Floating Point 16
    INT8 = "int8"  # 8位整数
    INT4 = "int4"  # 4位整数


class ModelType(str, Enum):
    """模型类型"""

    CAUSAL_LM = "causal_lm"  # 因果语言模型 (GPT, LLaMA)
    SEQ2SEQ = "seq2seq"  # 序列到序列 (T5, BART)
    CLASSIFICATION = "classification"  # 分类模型


@dataclass
class LoRAConfig:
    """LoRA 配置"""

    r: int = 8  # LoRA 秩
    lora_alpha: int = 16  # LoRA alpha 参数
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    lora_dropout: float = 0.05  # Dropout
    bias: str = "none"  # bias 类型
    task_type: str = "CAUSAL_LM"  # 任务类型

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QLoRAConfig(LoRAConfig):
    """QLoRA 配置"""

    load_in_4bit: bool = True
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_quant_type: str = "nf4"  # 归一化浮点数
    bnb_4bit_compute_dtype: str = "bfloat16"


@dataclass
class AdaLoRAConfig(LoRAConfig):
    """AdaLoRA 配置（自适应秩分配）

    训练过程中动态裁剪不重要的奇异值，把参数预算分配给更需要的层，
    因此需要额外的「总秩预算」与「调度节奏」参数。
    """

    target_r: int = 8  # 最终保留的平均秩（参数预算）
    init_r: int = 12  # 初始秩，训练中逐步裁剪到 target_r
    tinit: int = 0  # 前多少步只 warmup 不裁剪
    tfinal: int = 0  # 第多少步停止裁剪
    deltaT: int = 1  # 每隔多少步裁剪一次
    orth_reg_weight: float = 0.5  # 正交正则权重，过大会限制表达能力
    total_step: Optional[int] = None  # 训练总步数，用于自动推导 tinit / tfinal

    def __post_init__(self):
        # AdaLoRA 的 r 语义为初始秩，保持与 LoRA 字段兼容
        self.r = self.init_r

    def to_dict(self) -> Dict[str, Any]:
        return {
            "r": self.r,
            "init_r": self.init_r,
            "target_r": self.target_r,
            "lora_alpha": self.lora_alpha,
            "target_modules": list(self.target_modules),
            "lora_dropout": self.lora_dropout,
            "bias": self.bias,
            "task_type": self.task_type,
            "tinit": self.tinit,
            "tfinal": self.tfinal,
            "deltaT": self.deltaT,
            "orth_reg_weight": self.orth_reg_weight,
            "total_step": self.total_step,
        }


@dataclass
class IA3Config(LoRAConfig):
    """IA³ 配置（Infused Adapter by Inhibiting and Amplifying Inner Activations）

    不学习低秩矩阵，而是学习逐通道缩放向量，可训练参数量约为 LoRA 的十分之一。
    """

    feedforward_modules: List[str] = field(default_factory=lambda: ["down_proj"])
    modules_to_save: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_modules": list(self.target_modules),
            "feedforward_modules": list(self.feedforward_modules),
            "modules_to_save": list(self.modules_to_save) if self.modules_to_save else None,
            "task_type": self.task_type,
        }


@dataclass
class PreferenceConfig:
    """偏好对齐配置（DPO / ORPO 共用）

    ``beta`` 在 DPO 中控制偏离参考模型的惩罚强度，在 ORPO 中是 odds-ratio
    损失项的权重；两者语义相近但不可直接互相调参，因此分开给出推荐默认值。
    """

    beta: float = 0.1  # DPO: KL 惩罚系数；ORPO: OR 损失权重
    max_length: int = 512  # prompt + chosen/rejected 拼接后的总长度
    max_prompt_length: int = 128  # prompt 单独截断长度
    loss_type: str = "sigmoid"  # DPO 损失形式：sigmoid / hinge / ipo
    label_smoothing: float = 0.0  # 偏好标签平滑，缓解过拟合

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingConfig:
    """训练配置"""

    # 基础训练参数
    output_dir: str = "./checkpoints"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_steps: int = -1

    # 精度设置
    fp16: bool = False
    bf16: bool = False
    gradient_checkpointing: bool = False

    # 优化器和调度器
    optim: str = "adamw_torch"
    lr_scheduler_type: str = "cosine"

    # 日志和保存
    logging_steps: int = 10
    save_strategy: str = "epoch"
    evaluation_strategy: str = "epoch"
    save_total_limit: int = 3

    # 其他
    seed: int = 42
    report_to: List[str] = field(default_factory=lambda: ["tensorboard"])

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DataConfig:
    """数据配置"""

    dataset_name: str = ""
    dataset_path: Optional[str] = None
    text_column: str = "text"
    label_column: Optional[str] = None
    max_seq_length: int = 512
    train_split: str = "train"
    eval_split: str = "test"
    test_size: float = 0.1
    shuffle: bool = True
    seed: int = 42

    # 数据处理
    truncation: bool = True
    padding: str = "max_length"
    add_special_tokens: bool = True


@dataclass
class EvaluationConfig:
    """评估配置"""

    metrics: List[str] = field(default_factory=lambda: ["perplexity"])
    eval_batch_size: int = 8
    max_eval_samples: Optional[int] = None
    generate_during_training: bool = True
    num_beams: int = 4
    max_new_tokens: int = 128
    temperature: float = 1.0


class Config:
    """全局配置"""

    def __init__(
        self,
        model_name_or_path: str,
        finetuning_method: FinetuningMethod = FinetuningMethod.LORA,
        output_dir: str = "./checkpoints",
    ):
        # 模型配置
        self.model_name_or_path = model_name_or_path
        self.model_type = ModelType.CAUSAL_LM
        self.finetuning_method = finetuning_method
        self.quantization_level = QuantizationLevel.FP16

        # 各种子配置
        self.training = TrainingConfig(output_dir=output_dir)
        self.data = DataConfig()
        self.evaluation = EvaluationConfig()
        # 偏好对齐参数对所有方法都存在，便于 YAML 往返时结构稳定；
        # 只有 DPO / ORPO 的训练路径会真正读它。
        self.preference = PreferenceConfig()

        # 根据微调方法设置默认配置
        self._setup_method_defaults()

    def _setup_method_defaults(self):
        """根据微调方法设置默认配置"""
        if self.finetuning_method == FinetuningMethod.LORA:
            self.lora_config = LoRAConfig()
            self.training.learning_rate = 2e-4

        elif self.finetuning_method == FinetuningMethod.QLORA:
            self.lora_config = QLoRAConfig()
            self.quantization_level = QuantizationLevel.INT4
            self.training.learning_rate = 2e-4
            self.training.bf16 = True

        elif self.finetuning_method == FinetuningMethod.ADALORA:
            self.lora_config = AdaLoRAConfig(
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ]
            )
            self.training.learning_rate = 3e-4

        elif self.finetuning_method == FinetuningMethod.IA3:
            self.lora_config = IA3Config(
                target_modules=["q_proj", "v_proj", "down_proj"],
                feedforward_modules=["down_proj"],
            )
            self.training.learning_rate = 3e-3

        elif self.finetuning_method == FinetuningMethod.FULL:
            self.training.learning_rate = 5e-6
            self.training.gradient_checkpointing = True

        elif self.finetuning_method in (
            FinetuningMethod.DPO,
            FinetuningMethod.ORPO,
        ):
            # 偏好对齐用远小于 SFT 的学习率：目标是在已有指令遵循能力上做微调，
            # 学习率过大会直接把模型推向"永远给长回答"的退化方向。
            self.training.learning_rate = 5e-7

    def save_to_yaml(self, filepath: str):
        """保存配置到 YAML 文件"""
        import yaml

        config_dict = {
            "model_name_or_path": self.model_name_or_path,
            "model_type": self.model_type.value,
            "finetuning_method": self.finetuning_method.value,
            "quantization_level": self.quantization_level.value,
            "training": self.training.to_dict(),
            "data": asdict(self.data),
            "evaluation": asdict(self.evaluation),
            "preference": self.preference.to_dict(),
        }

        if hasattr(self, "lora_config"):
            config_dict["lora"] = self.lora_config.to_dict()

        with open(filepath, "w", encoding="utf-8") as f:
            yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)

    @classmethod
    def from_yaml(cls, filepath: str) -> "Config":
        """从 YAML 文件加载配置"""
        import yaml

        with open(filepath, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)

        config = cls(
            model_name_or_path=config_dict["model_name_or_path"],
            finetuning_method=FinetuningMethod(config_dict.get("finetuning_method", "lora")),
        )

        # 更新训练配置
        if "training" in config_dict:
            for k, v in config_dict["training"].items():
                if hasattr(config.training, k):
                    setattr(config.training, k, v)

        # 更新数据配置
        if "data" in config_dict:
            for k, v in config_dict["data"].items():
                if hasattr(config.data, k):
                    setattr(config.data, k, v)

        # 更新评估配置
        if "evaluation" in config_dict:
            for k, v in config_dict["evaluation"].items():
                if hasattr(config.evaluation, k):
                    setattr(config.evaluation, k, v)

        # 偏好对齐配置（对所有方法都保留，切换方法后参数不丢）
        if "preference" in config_dict and config_dict["preference"]:
            for k, v in config_dict["preference"].items():
                if hasattr(config.preference, k):
                    setattr(config.preference, k, v)

        # 更新 LoRA / QLoRA 配置（仅在该方法下存在 lora_config 时生效）
        if "lora" in config_dict and hasattr(config, "lora_config"):
            for k, v in config_dict["lora"].items():
                if hasattr(config.lora_config, k):
                    setattr(config.lora_config, k, v)

        return config

    def __repr__(self) -> str:
        return (
            f"Config(model={self.model_name_or_path}, "
            f"method={self.finetuning_method.value}, "
            f"lr={self.training.learning_rate})"
        )

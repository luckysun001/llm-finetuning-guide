"""显存估算工具（零外部依赖，纯公式计算）。

根据模型参数量、微调方法、精度、batch size 与序列长度，估算训练所需显存，
帮助读者在做硬件选型时快速判断「这张卡够不够」。

估算模型（经验近似，非精确值）：
- 模型权重：params × bytes_per_param
- 梯度：trainable_params × bytes_per_param
- AdamW 优化器状态：trainable_params × 2 × bytes_per_param（一阶 + 二阶动量）
- 激活值：layers × hidden × seq_len × batch × bytes × ACT_FACTOR（经验系数）
- 另有 10%-20% 的碎片/临时缓冲余量

注意：实际显存受 Kernel 实现、梯度检查点、序列打包、框架开销等影响，
本工具只用于量级判断，不能作为精确承诺。
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict

# 每参数字节数
_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1, "int4": 0.5}
# 激活值经验系数（含注意力中间量、前馈中间量等）
_ACT_FACTOR = 12.0
# 显存碎片与临时缓冲余量
_OVERHEAD = 1.15

# 常见模型默认配置（参数量 B / 层数 / 隐藏维），用于 --model 速查
KNOWN_MODELS: Dict[str, Dict[str, float]] = {
    "bloom-560m": {"params_b": 0.56, "layers": 24, "hidden": 1024},
    "llama-2-7b": {"params_b": 7.0, "layers": 32, "hidden": 4096},
    "llama-3-8b": {"params_b": 8.0, "layers": 32, "hidden": 4096},
    "qwen2-7b": {"params_b": 7.0, "layers": 28, "hidden": 3584},
    "qwen2-72b": {"params_b": 72.0, "layers": 80, "hidden": 8192},
    "chatglm3-6b": {"params_b": 6.0, "layers": 28, "hidden": 4096},
    "gpt2": {"params_b": 0.124, "layers": 12, "hidden": 768},
}


@dataclass
class MemoryEstimate:
    """显存估算结果（单位 GiB）"""

    method: str
    precision: str
    total_gib: float
    weights_gib: float
    gradients_gib: float
    optimizer_gib: float
    activations_gib: float
    overhead_gib: float
    trainable_params: float
    trainable_ratio: float
    recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _gib(parameters: float, bytes_per_param: float) -> float:
    return parameters * bytes_per_param / (1024**3)


def estimate_memory(
    params_b: float,
    method: str = "lora",
    precision: str = "fp16",
    batch_size: int = 1,
    seq_len: int = 512,
    layers: int = 32,
    hidden: int = 4096,
    lora_rank: int = 8,
    gradient_checkpointing: bool = False,
) -> MemoryEstimate:
    """估算训练显存。

    Args:
        params_b: 模型参数量（单位：十亿 / B）。
        method: full / lora / qlora。
        precision: 训练精度 fp32 / fp16 / bf16。
        batch_size: 单卡 batch size。
        seq_len: 序列长度。
        layers: Transformer 层数。
        hidden: 隐藏层维度。
        lora_rank: LoRA 秩（用于估算可训练参数）。
        gradient_checkpointing: 是否启用梯度检查点（牺牲速度换显存）。

    Returns:
        ``MemoryEstimate``，各分项与总显存（GiB）。
    """
    method = method.lower()
    precision = precision.lower()
    if method not in ("full", "lora", "qlora"):
        raise ValueError(f"不支持的微调方法: {method}，可选 full/lora/qlora")
    if precision not in _BYTES:
        raise ValueError(f"不支持的精度: {precision}，可选 {list(_BYTES)}")

    params = params_b * 1e9
    bytes_per_param = _BYTES[precision]

    # 1. 模型权重：QLoRA 基座用 4-bit
    weight_bytes = 0.5 if method == "qlora" else bytes_per_param
    weights = _gib(params, weight_bytes)

    # 2. 可训练参数量：全参 = 全部；LoRA/QLoRA 约为 2*rank*(hidden+layers*hidden) 的量级
    if method == "full":
        trainable = params
    else:
        trainable = 2.0 * lora_rank * hidden * (layers + 2)

    gradients = _gib(trainable, bytes_per_param)
    optimizer = _gib(trainable, bytes_per_param * 2)  # AdamW: m + v

    # 3. 激活值：梯度检查点可大幅降低（约 1/3）
    act_factor = _ACT_FACTOR / 3 if gradient_checkpointing else _ACT_FACTOR
    activations_gib = (
        layers * hidden * seq_len * batch_size * bytes_per_param * act_factor / (1024**3)
    )

    subtotal = weights + gradients + optimizer + activations_gib
    overhead = subtotal * (_OVERHEAD - 1)
    total = subtotal * _OVERHEAD

    # 4. 硬件建议
    if total <= 8:
        rec = "消费级 8GB 显卡（如 RTX 4060）通常够用"
    elif total <= 16:
        rec = "建议 16GB 显卡（如 RTX 4090 24GB 更宽裕）"
    elif total <= 24:
        rec = "建议 24GB 显卡（如 RTX 3090/4090），或启用梯度检查点"
    elif total <= 48:
        rec = "建议 48GB+ 专业卡（A6000）或多卡并行 / QLoRA"
    else:
        rec = "单卡难以承载，建议 QLoRA + 多卡 / 梯度检查点 / ZeRO"

    return MemoryEstimate(
        method=method,
        precision=precision,
        total_gib=round(total, 2),
        weights_gib=round(weights, 2),
        gradients_gib=round(gradients, 2),
        optimizer_gib=round(optimizer, 2),
        activations_gib=round(activations_gib, 2),
        overhead_gib=round(overhead, 2),
        trainable_params=trainable,
        trainable_ratio=round(trainable / params, 6),
        recommendation=rec,
    )


def estimate_from_model(
    model_name: str,
    method: str = "lora",
    precision: str = "fp16",
    batch_size: int = 1,
    seq_len: int = 512,
    lora_rank: int = 8,
    gradient_checkpointing: bool = False,
) -> MemoryEstimate:
    """用内置常见模型配置估算；未知名模型抛 ValueError。"""
    key = model_name.lower().split("/")[-1]
    if key not in KNOWN_MODELS:
        raise ValueError(
            f"未知模型 {model_name}；请用 --params-b/--layers/--hidden 手动指定，"
            f"已知模型: {', '.join(KNOWN_MODELS)}"
        )
    cfg = KNOWN_MODELS[key]
    return estimate_memory(
        params_b=cfg["params_b"],
        method=method,
        precision=precision,
        batch_size=batch_size,
        seq_len=seq_len,
        layers=int(cfg["layers"]),
        hidden=int(cfg["hidden"]),
        lora_rank=lora_rank,
        gradient_checkpointing=gradient_checkpointing,
    )

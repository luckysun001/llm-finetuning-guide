"""偏好对齐：DPO / ORPO。

分两层，避免为了跑单测就去装 torch + trl：

* **零依赖层**：偏好对数据结构 / 校验 / JSONL 读取 / DPO 与 ORPO 损失的纯
  Python 实现。这些是"配置对不对、数学对不对"的部分，必须能在 CPU、无 GPU、
  无重型依赖的环境里验证。
* **训练器层**：:func:`create_preference_trainer` 与 :class:`PreferenceFinetuner`
  按需导入 ``trl`` / ``transformers``，缺失时给出可执行的安装命令。

ORPO 的 ``ORPOTrainer`` 是 TRL 0.8 才引入的；仓库原约束 ``trl = "^0.7"``
（等价于 ``<0.8``）下根本没有这个类，所以这里会显式检查版本能力并报错，
而不是让调用方收到一个莫名其妙的 ``ImportError``。
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from llm_finetuning.config import Config, FinetuningMethod

__all__ = [
    "PreferencePair",
    "validate_preference_pairs",
    "load_preference_pairs",
    "log_sigmoid",
    "dpo_loss",
    "orpo_odds_ratio_loss",
    "orpo_total_loss",
    "preference_accuracy",
    "create_preference_trainer",
    "PreferenceFinetuner",
]

#: exp(logp) 接近 1 时 log(1-p) 会趋于 -inf，限制对数几率在有限区间内。
_MIN_LOGP = -1e-6
_MAX_LOG_ODDS = 20.0


@dataclass(frozen=True)
class PreferencePair:
    """一条偏好样本：同一个 prompt 下的优选回答与劣选回答。"""

    prompt: str
    chosen: str
    rejected: str

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)

    @classmethod
    def from_any(cls, item: Any) -> "PreferencePair":
        """从 dict / PreferencePair / 带同名属性的对象构造偏好对。

        Raises:
            TypeError: 传入类型无法提取出三个字段。
            ValueError: 字段存在但取值不是字符串。
        """
        if isinstance(item, cls):
            return item
        if isinstance(item, Mapping):
            source: Mapping[str, Any] = item
        elif all(hasattr(item, field) for field in ("prompt", "chosen", "rejected")):
            source = {
                "prompt": item.prompt,
                "chosen": item.chosen,
                "rejected": item.rejected,
            }
        else:
            raise TypeError(
                f"偏好样本必须是 dict 或含 prompt/chosen/rejected 的对象，"
                f"收到 {type(item).__name__}"
            )

        values: Dict[str, str] = {}
        for field in ("prompt", "chosen", "rejected"):
            value = source.get(field)
            if not isinstance(value, str):
                raise ValueError(f"字段 {field!r} 必须是字符串，收到 {type(value).__name__}")
            values[field] = value
        return cls(**values)


def validate_preference_pairs(pairs: Iterable[Any]) -> List[str]:
    """一次性列出所有格式问题，返回空列表表示全部合法。

    逐条收集而不是遇到第一条就抛：偏好数据集动辄几千条，用户需要一次看到
    全部坏样本，而不是修一条跑一次。
    """
    problems: List[str] = []
    for index, raw in enumerate(pairs):
        try:
            pair = PreferencePair.from_any(raw)
        except (TypeError, ValueError) as exc:
            problems.append(f"第 {index} 条：{exc}")
            continue
        for field in ("prompt", "chosen", "rejected"):
            if not getattr(pair, field).strip():
                problems.append(f"第 {index} 条：字段 {field!r} 为空")
        if pair.chosen == pair.rejected:
            problems.append(f"第 {index} 条：chosen 与 rejected 完全相同，没有偏好信号")
    return problems


def load_preference_pairs(path: str | Path) -> List[PreferencePair]:
    """读取 JSONL 偏好数据，每行一个 ``{"prompt": ..., "chosen": ..., "rejected": ...}``。

    Raises:
        FileNotFoundError: 文件不存在。
        ValueError: JSON 解析失败或字段校验不通过（错误信息带行号）。
    """
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"偏好数据文件不存在: {dataset_path}")

    pairs: List[PreferencePair] = []
    with dataset_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{dataset_path}:{line_number} JSON 解析失败: {exc.msg}") from exc
            try:
                pairs.append(PreferencePair.from_any(raw))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{dataset_path}:{line_number} {exc}") from exc

    if not pairs:
        raise ValueError(f"{dataset_path} 中没有有效的偏好样本")
    problems = validate_preference_pairs(pairs)
    if problems:
        raise ValueError("偏好数据校验失败:\n" + "\n".join(problems[:10]))
    return pairs


def log_sigmoid(x: float) -> float:
    """数值稳定的 ``log(sigmoid(x))``：``-log(1+exp(-x))``。

    直接算 ``log(1/(1+exp(-x)))`` 在 ``x`` 很负时会因 ``exp(-x)`` 溢出为 inf，
    偏好对齐里的 logits 动辄几百，必须走 softplus 稳定形式。
    """
    if x >= 0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))


def _log_odds(logp: float) -> float:
    """由序列对数概率求对数几率 ``log(p/(1-p))``，并夹到有限范围。"""
    if not math.isfinite(logp):
        return -_MAX_LOG_ODDS
    # p 不能真的取到 1，否则 log(1-p) 为 -inf
    p = math.exp(min(max(logp, -700.0), _MIN_LOGP))
    odds = p / (1.0 - p)
    return max(-_MAX_LOG_ODDS, min(math.log(odds), _MAX_LOG_ODDS))


def dpo_loss(
    policy_chosen_logps: float,
    policy_rejected_logps: float,
    reference_chosen_logps: float,
    reference_rejected_logps: float,
    beta: float = 0.1,
) -> float:
    """DPO 单样本损失：``-log σ(β·[(πθ−πref)_chosen − (πθ−πref)_rejected])``。

    这是 TRL ``DPOTrainer`` 的 ``sigmoid`` 损失形式。参考模型通过两个 logps
    参与计算，因此不需要显式奖励模型。
    """
    implicit_reward = beta * (
        (policy_chosen_logps - reference_chosen_logps)
        - (policy_rejected_logps - reference_rejected_logps)
    )
    return -log_sigmoid(implicit_reward)


def orpo_odds_ratio_loss(
    policy_chosen_logps: float,
    policy_rejected_logps: float,
    beta: float = 0.1,
) -> float:
    """ORPO 的 odds-ratio 项：``-β·log σ(log OR(chosen) − log OR(rejected))``。

    与 DPO 不同，ORPO 不需要参考模型：偏好信号来自策略模型自身对两个回答的
    对数几率差。
    """
    log_ratio = _log_odds(policy_chosen_logps) - _log_odds(policy_rejected_logps)
    return -beta * log_sigmoid(log_ratio)


def orpo_total_loss(
    chosen_nll: float,
    policy_chosen_logps: float,
    policy_rejected_logps: float,
    beta: float = 0.1,
) -> float:
    """ORPO 完整损失 = chosen 的 SFT 负对数似然 + odds-ratio 项。

    保留 SFT 项是为了防止模型只学会"拉大差距"却不再生成通顺的回答。
    """
    return chosen_nll + orpo_odds_ratio_loss(policy_chosen_logps, policy_rejected_logps, beta=beta)


def preference_accuracy(
    chosen_rewards: Iterable[float],
    rejected_rewards: Iterable[float],
) -> float:
    """偏好准确率：chosen 奖励严格大于 rejected 的样本比例。

    Returns:
        ``[0, 1]``；无样本时返回 0.0 而不是制造 NaN。
    """
    # 长度不等说明奖励数组没有一一对应，静默截断会给出虚假的准确率
    pairs: List[Tuple[float, float]] = list(zip(chosen_rewards, rejected_rewards, strict=True))
    if not pairs:
        return 0.0
    return sum(1 for chosen, rejected in pairs if chosen > rejected) / len(pairs)


def create_preference_trainer(
    config: Config,
    *,
    model: Any,
    tokenizer: Any,
    train_dataset: Any,
    eval_dataset: Optional[Any] = None,
    callbacks: Optional[Iterable[Any]] = None,
) -> Any:
    """构造 TRL 的 DPOTrainer / ORPOTrainer。

    Raises:
        ValueError: 微调方法不是 DPO / ORPO。
        ImportError: 未安装 trl / transformers，或 trl 版本过旧没有 ORPOTrainer。
    """
    method = config.finetuning_method
    if method not in (FinetuningMethod.DPO, FinetuningMethod.ORPO):
        raise ValueError(f"偏好对齐训练器只支持 DPO / ORPO，收到 {method}")

    try:
        import trl
    except ImportError as exc:
        raise ImportError(
            "偏好对齐需要 trl，请执行: pip install 'trl>=0.8,<1'（或用 poetry 安装 full extra）"
        ) from exc

    if method == FinetuningMethod.ORPO and not hasattr(trl, "ORPOTrainer"):
        version = getattr(trl, "__version__", "未知")
        raise ImportError(
            f"ORPO 需要 TRL >= 0.8（ORPOTrainer 是 0.8 才加入的），当前 trl {version}。"
            "请执行: pip install 'trl>=0.8,<1'"
        )

    try:
        from transformers import TrainingArguments
    except ImportError as exc:
        raise ImportError(
            "偏好对齐需要 transformers，请执行: pip install 'transformers>=4.35'"
        ) from exc

    training = config.training
    preference = config.preference
    training_args = TrainingArguments(
        output_dir=training.output_dir,
        num_train_epochs=training.num_train_epochs,
        per_device_train_batch_size=training.per_device_train_batch_size,
        per_device_eval_batch_size=training.per_device_eval_batch_size,
        gradient_accumulation_steps=training.gradient_accumulation_steps,
        learning_rate=training.learning_rate,
        weight_decay=training.weight_decay,
        warmup_steps=training.warmup_steps,
        max_steps=training.max_steps,
        fp16=training.fp16,
        bf16=training.bf16,
        logging_steps=training.logging_steps,
        save_strategy=training.save_strategy,
        save_total_limit=training.save_total_limit,
        gradient_checkpointing=training.gradient_checkpointing,
        report_to=training.report_to,
        # DPOTrainer 需要原始列名来区分 prompt / chosen / rejected，
        # 默认 True 会把这些列当无用列删掉。
        remove_unused_columns=False,
    )

    trainer_cls = trl.DPOTrainer if method == FinetuningMethod.DPO else trl.ORPOTrainer
    return trainer_cls(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        beta=preference.beta,
        max_length=preference.max_length,
        max_prompt_length=preference.max_prompt_length,
        callbacks=list(callbacks) if callbacks else None,
    )


class PreferenceFinetuner:
    """偏好对齐微调器：复用 :class:`LoRAFinetuner` 的模型加载与适配器保存。

    延迟导入 ``LoRAFinetuner``，避免只做数据校验的调用方也需要 transformers。
    """

    def __init__(self, config: Config):
        if config.finetuning_method not in (FinetuningMethod.DPO, FinetuningMethod.ORPO):
            raise ValueError(
                f"PreferenceFinetuner 只支持 DPO / ORPO，收到 {config.finetuning_method}"
            )
        self.config = config
        self.model: Any = None
        self.tokenizer: Any = None
        self.peft_config: Any = None
        self.trainer: Any = None
        self._base: Any = None

    def _ensure_base(self) -> Any:
        if self._base is None:
            from llm_finetuning.methods.lora import LoRAFinetuner

            self._base = LoRAFinetuner(self.config)
        return self._base

    def load_model_and_tokenizer(self) -> tuple:
        """加载基座模型与分词器（委托给 LoRAFinetuner）。"""
        base = self._ensure_base()
        self.model, self.tokenizer = base.load_model_and_tokenizer()
        return self.model, self.tokenizer

    def apply_lora(self) -> Any:
        """把 LoRA 适配器挂到模型上（偏好对齐同样只需要训练适配器）。"""
        base = self._ensure_base()
        self.model = base.apply_lora()
        self.peft_config = base.peft_config
        return self.model

    def train(
        self,
        train_dataset: Any,
        eval_dataset: Optional[Any] = None,
        callbacks: Any = None,
    ) -> Any:
        """用 TRL 的 DPOTrainer / ORPOTrainer 训练。"""
        self.trainer = create_preference_trainer(
            self.config,
            model=self.model,
            tokenizer=self.tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            callbacks=callbacks,
        )
        self.trainer.train()
        return self.trainer

    def save_model(self, output_dir: Optional[str] = None) -> None:
        """只保存 LoRA 适配器（与 SFT 路径一致）。"""
        import os

        base = self._ensure_base()
        target = output_dir or self.config.training.output_dir
        os.makedirs(target, exist_ok=True)
        base.model = self.model
        base.tokenizer = self.tokenizer
        base.save_model(target)

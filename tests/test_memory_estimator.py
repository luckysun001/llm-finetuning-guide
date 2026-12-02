"""显存估算工具测试（纯计算，无 GPU 依赖）。"""

import pytest

from llm_finetuning import MemoryEstimate, estimate_from_model, estimate_memory
from llm_finetuning.utils.memory_estimator import KNOWN_MODELS


class TestEstimateMemory:
    def test_qlora_less_than_full(self):
        common = dict(params_b=7, batch_size=1, seq_len=512)
        qlora = estimate_memory(method="qlora", **common)
        full = estimate_memory(method="full", **common)
        assert qlora.total_gib < full.total_gib
        assert qlora.trainable_ratio < 0.01
        assert full.trainable_ratio == 1.0

    def test_precision_scales_weights(self):
        fp32 = estimate_memory(params_b=7, method="lora", precision="fp32")
        fp16 = estimate_memory(params_b=7, method="lora", precision="fp16")
        assert fp32.weights_gib > fp16.weights_gib

    def test_batch_and_seq_scale_activations(self):
        small = estimate_memory(params_b=7, batch_size=1, seq_len=512)
        large = estimate_memory(params_b=7, batch_size=4, seq_len=2048)
        assert large.activations_gib > small.activations_gib

    def test_gradient_checkpointing_reduces_activations(self):
        normal = estimate_memory(params_b=7, gradient_checkpointing=False)
        checkpointed = estimate_memory(params_b=7, gradient_checkpointing=True)
        assert checkpointed.activations_gib < normal.activations_gib

    def test_all_components_present(self):
        est = estimate_memory(params_b=7)
        assert isinstance(est, MemoryEstimate)
        assert est.total_gib > 0
        assert est.weights_gib > 0
        assert est.overhead_gib > 0
        assert est.recommendation

    def test_to_dict(self):
        assert estimate_memory(params_b=1).to_dict()["method"] == "lora"

    def test_invalid_method(self):
        with pytest.raises(ValueError, match="不支持的微调方法"):
            estimate_memory(params_b=7, method="unknown")

    def test_invalid_precision(self):
        with pytest.raises(ValueError, match="不支持的精度"):
            estimate_memory(params_b=7, precision="unknown")


class TestEstimateFromModel:
    def test_known_model(self):
        est = estimate_from_model("llama-2-7b", method="qlora")
        assert est.total_gib > 0
        assert "llama" not in est.recommendation  # 建议是硬件描述，不含模型名

    def test_known_models_all_estimable(self):
        for name in KNOWN_MODELS:
            assert estimate_from_model(name).total_gib > 0

    def test_unknown_model(self):
        with pytest.raises(ValueError, match="未知模型"):
            estimate_from_model("no-such-model-123b")

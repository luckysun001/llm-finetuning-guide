"""训练引擎测试：只覆盖不触发真实模型下载/训练的部分。"""

import json
import sys

import pytest

from llm_finetuning.config import Config, FinetuningMethod
from llm_finetuning.engine import FinetuningEngine, TrainingCallback


def make_config(tmp_path):
    return Config(
        model_name_or_path="fake-model",
        finetuning_method=FinetuningMethod.LORA,
        output_dir=str(tmp_path / "out"),
    )


class TestFinetuningEngineInit:
    def test_initializes_empty_state(self, tmp_path):
        engine = FinetuningEngine(make_config(tmp_path))
        assert engine.finetuner is None
        assert engine.evaluator is None
        assert engine.callbacks == []
        assert engine.train_history == {
            "train_loss": [],
            "eval_loss": [],
            "learning_rate": [],
        }

    def test_add_callback_preserves_order(self, tmp_path):
        engine = FinetuningEngine(make_config(tmp_path))
        first = TrainingCallback()
        second = TrainingCallback()
        engine.add_callback(first)
        engine.add_callback(second)
        assert engine.callbacks == [first, second]

    def test_callback_default_methods_are_noops(self):
        cb = TrainingCallback()
        assert cb.on_train_begin() is None
        assert cb.on_train_end() is None
        assert cb.on_epoch_begin(1) is None
        assert cb.on_epoch_end(1, {"loss": 0.5}) is None
        assert cb.on_step_begin(1) is None
        assert cb.on_step_end(1) is None


class TestLoadData:
    def test_loads_local_jsonl_and_splits(self, tmp_path):
        # datasets 属于 minimal/full extra，CI 只装基础依赖（与 test_processor 的
        # pyarrow 用例同一处理方式），环境不具备时跳过而不是伪装成通过
        try:
            from datasets import Dataset  # noqa: F401
        except ImportError as exc:
            pytest.skip(f"datasets 不可用（可选 extra）: {exc}")

        path = tmp_path / "data.jsonl"
        rows = [{"instruction": f"任务{i}", "input": "", "output": f"结果{i}"} for i in range(20)]
        path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
            encoding="utf-8",
        )

        engine = FinetuningEngine(make_config(tmp_path))
        train, eval_ = engine.load_data(dataset_path=str(path))

        assert len(train) > 0 and len(eval_) > 0
        assert len(train) + len(eval_) == len(rows)

    def test_missing_datasets_reports_install_hint(self, tmp_path, monkeypatch):
        """datasets 不可用时应提示补装 extra，而不是抛裸 ImportError"""
        path = tmp_path / "data.jsonl"
        path.write_text('{"instruction": "a", "input": "", "output": "b"}\n', encoding="utf-8")
        monkeypatch.setitem(sys.modules, "datasets", None)
        engine = FinetuningEngine(make_config(tmp_path))

        with pytest.raises(ImportError, match=r"\[minimal\]"):
            engine.load_data(dataset_path=str(path))

    def test_unsupported_extension_raises(self, tmp_path):
        path = tmp_path / "data.txt"
        path.write_text("内容", encoding="utf-8")
        engine = FinetuningEngine(make_config(tmp_path))
        try:
            engine.load_data(dataset_path=str(path))
        except ValueError as exc:
            assert "不支持的文件格式" in str(exc)
        else:
            raise AssertionError("应抛出 ValueError")


class TestMergeAndSave:
    def test_delegates_to_finetuner_with_default_path(self, tmp_path):
        engine = FinetuningEngine(make_config(tmp_path))

        class FakeFinetuner:
            def __init__(self):
                self.args = None

            def merge_and_save(self, path):
                self.args = path

        fake = FakeFinetuner()
        engine.finetuner = fake

        result = engine.merge_and_save()
        assert result.endswith("merged_model")
        assert fake.args == result

    def test_explicit_output_dir(self, tmp_path):
        engine = FinetuningEngine(make_config(tmp_path))
        target = str(tmp_path / "custom")

        class FakeFinetuner:
            def __init__(self):
                self.args = None

            def merge_and_save(self, path):
                self.args = path

        fake = FakeFinetuner()
        engine.finetuner = fake
        assert engine.merge_and_save(target) == target
        assert fake.args == target

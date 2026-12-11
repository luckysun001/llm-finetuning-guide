"""偏好对齐（DPO / ORPO）测试：数学与数据层零依赖，训练器层验证降级路径。"""

import json
import math

import pytest

from llm_finetuning.config import Config, FinetuningMethod
from llm_finetuning.methods import preference as pref
from llm_finetuning.methods.adapters import build_peft_config_dict


class TestPreferencePair:
    def test_from_dict_and_to_dict(self):
        pair = pref.PreferencePair.from_any(
            {"prompt": "审批贷款吗", "chosen": "先核收入", "rejected": "直接放款"}
        )
        assert pair.prompt == "审批贷款吗"
        assert pair.to_dict()["chosen"] == "先核收入"

    def test_from_object_with_attributes(self):
        class Raw:
            prompt = "p"

            chosen = "c"

            rejected = "r"

        pair = pref.PreferencePair.from_any(Raw())
        assert (pair.prompt, pair.chosen, pair.rejected) == ("p", "c", "r")

    def test_from_any_accepts_extra_keys(self):
        pair = pref.PreferencePair.from_any(
            {"prompt": "p", "chosen": "c", "rejected": "r", "source": "manual"}
        )
        assert pair.chosen == "c"

    def test_idempotent(self):
        pair = pref.PreferencePair("p", "c", "r")
        assert pref.PreferencePair.from_any(pair) is pair

    def test_wrong_type_raises_type_error(self):
        with pytest.raises(TypeError, match="prompt/chosen/rejected"):
            pref.PreferencePair.from_any(42)

    def test_missing_field_raises_value_error(self):
        with pytest.raises(ValueError, match="rejected.*字符串"):
            pref.PreferencePair.from_any({"prompt": "p", "chosen": "c"})

    def test_non_string_field_raises_value_error(self):
        with pytest.raises(ValueError, match="chosen.*字符串"):
            pref.PreferencePair.from_any({"prompt": "p", "chosen": 1, "rejected": "r"})


class TestValidation:
    def test_valid_pairs_have_no_problems(self):
        assert (
            pref.validate_preference_pairs([{"prompt": "p", "chosen": "好", "rejected": "差"}])
            == []
        )

    def test_reports_empty_fields_and_identical_answers(self):
        problems = pref.validate_preference_pairs(
            [
                {"prompt": " ", "chosen": "好", "rejected": "差"},
                {"prompt": "p", "chosen": "一样", "rejected": "一样"},
            ]
        )
        assert any("prompt" in p and "为空" in p for p in problems)
        assert any("完全相同" in p for p in problems)

    def test_collects_all_bad_items_in_one_pass(self):
        problems = pref.validate_preference_pairs(
            [
                "not a mapping",
                {"prompt": "p", "chosen": "", "rejected": "r"},
                {"prompt": "q", "chosen": "a", "rejected": "b"},
            ]
        )
        assert len(problems) == 2


class TestLoadPreferencePairs:
    def test_loads_jsonl_and_skips_blank_lines(self, tmp_path):
        path = tmp_path / "prefs.jsonl"
        path.write_text(
            "\n".join(
                [
                    json.dumps(
                        {"prompt": "p1", "chosen": "好", "rejected": "差"}, ensure_ascii=False
                    ),
                    "",
                    json.dumps(
                        {"prompt": "p2", "chosen": "优", "rejected": "劣"}, ensure_ascii=False
                    ),
                ]
            ),
            encoding="utf-8",
        )
        pairs = pref.load_preference_pairs(path)
        assert [p.prompt for p in pairs] == ["p1", "p2"]

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="不存在"):
            pref.load_preference_pairs(tmp_path / "nope.jsonl")

    def test_bad_json_reports_line_number(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text("{ok}\n", encoding="utf-8")
        with pytest.raises(ValueError, match=":1 JSON 解析失败"):
            pref.load_preference_pairs(path)

    def test_empty_file(self, tmp_path):
        path = tmp_path / "empty.jsonl"
        path.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="没有有效"):
            pref.load_preference_pairs(path)

    def test_invalid_pair_reports_line_number(self, tmp_path):
        path = tmp_path / "identical.jsonl"
        path.write_text(
            json.dumps({"prompt": "p", "chosen": "same", "rejected": "same"}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="完全相同"):
            pref.load_preference_pairs(path)


class TestLossMath:
    def test_log_sigmoid_matches_direct_formula(self):
        for x in (-3.0, -0.5, 0.0, 0.5, 3.0):
            expected = math.log(1.0 / (1.0 + math.exp(-x)))
            assert pref.log_sigmoid(x) == pytest.approx(expected)

    def test_log_sigmoid_does_not_overflow_on_large_negative(self):
        assert pref.log_sigmoid(-1000.0) == pytest.approx(-1000.0, abs=1e-9)
        assert math.isfinite(pref.log_sigmoid(-1000.0))

    def test_dpo_loss_zero_reward_is_log_two(self):
        # 策略与参考一致时隐含奖励为 0，损失退化为 log 2
        assert pref.dpo_loss(1.0, 1.0, 1.0, 1.0, beta=0.1) == pytest.approx(math.log(2))

    def test_dpo_loss_rewards_preferred_answer(self):
        good = pref.dpo_loss(2.0, 1.0, 1.0, 2.0, beta=1.0)  # 隐含奖励 +2
        bad = pref.dpo_loss(1.0, 2.0, 2.0, 1.0, beta=1.0)  # 隐含奖励 -2
        assert good < math.log(2) < bad
        assert good == pytest.approx(-pref.log_sigmoid(2.0))

    def test_beta_scales_implicit_reward(self):
        strong = pref.dpo_loss(2.0, 1.0, 1.0, 2.0, beta=1.0)
        weak = pref.dpo_loss(2.0, 1.0, 1.0, 2.0, beta=0.5)
        assert weak > strong

    def test_orpo_prefers_higher_odds_for_chosen(self):
        good = pref.orpo_odds_ratio_loss(-0.1, -3.0, beta=0.1)
        bad = pref.orpo_odds_ratio_loss(-3.0, -0.1, beta=0.1)
        assert good < bad
        assert good >= 0.0

    def test_orpo_beta_zero_disables_regularizer(self):
        assert pref.orpo_odds_ratio_loss(-0.1, -3.0, beta=0.0) == 0.0

    def test_orpo_total_loss_includes_sft_nll(self):
        nll = 1.25
        total = pref.orpo_total_loss(nll, -0.1, -3.0, beta=0.1)
        assert total == pytest.approx(nll + pref.orpo_odds_ratio_loss(-0.1, -3.0, 0.1))

    def test_orpo_handles_extreme_logps(self):
        loss = pref.orpo_odds_ratio_loss(-1e3, -1e-9, beta=0.1)
        assert math.isfinite(loss)

    def test_preference_accuracy_uses_strict_comparison(self):
        # 3>1、1>0 命中；2==2、0.5==0.5 不算偏好正确
        assert pref.preference_accuracy([3.0, 2.0, 1.0, 0.5], [1.0, 2.0, 0.0, 0.5]) == 0.5
        assert pref.preference_accuracy([], []) == 0.0

    def test_preference_accuracy_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError):
            pref.preference_accuracy([1.0, 2.0], [0.0])


class TestConfigWiring:
    def test_removed_enum_values_are_gone(self):
        with pytest.raises(ValueError):
            FinetuningMethod("p_tuning")
        with pytest.raises(ValueError):
            FinetuningMethod("prefix_tuning")
        with pytest.raises(ValueError):
            FinetuningMethod("prompt_tuning")
        assert set(FinetuningMethod) == {
            FinetuningMethod.FULL,
            FinetuningMethod.LORA,
            FinetuningMethod.QLORA,
            FinetuningMethod.ADALORA,
            FinetuningMethod.IA3,
            FinetuningMethod.DPO,
            FinetuningMethod.ORPO,
        }

    @pytest.mark.parametrize("method", [FinetuningMethod.DPO, FinetuningMethod.ORPO])
    def test_preference_defaults(self, method):
        config = Config("dummy", finetuning_method=method)
        assert config.preference.beta == 0.1
        assert config.preference.max_length == 512
        assert config.training.learning_rate == 5e-7

    def test_dpo_peft_config_dict_is_explicitly_rejected(self):
        config = Config("dummy", finetuning_method=FinetuningMethod.DPO)
        with pytest.raises(ValueError, match="暂不支持生成"):
            build_peft_config_dict(config)

    def test_preference_survives_yaml_roundtrip(self, tmp_path):
        config = Config("dummy", finetuning_method=FinetuningMethod.ORPO)
        config.preference.beta = 0.25
        config.preference.max_prompt_length = 64
        path = tmp_path / "config.yaml"
        config.save_to_yaml(str(path))
        restored = Config.from_yaml(str(path))
        assert restored.finetuning_method == FinetuningMethod.ORPO
        assert restored.preference.beta == 0.25
        assert restored.preference.max_prompt_length == 64

    def test_yaml_without_preference_uses_defaults(self, tmp_path):
        path = tmp_path / "legacy.yaml"
        path.write_text(
            "model_name_or_path: dummy\nfinetuning_method: lora\n",
            encoding="utf-8",
        )
        assert Config.from_yaml(str(path)).preference.beta == 0.1


class TestTrainerGuards:
    def test_unsupported_method_rejected(self):
        config = Config("dummy", finetuning_method=FinetuningMethod.LORA)
        with pytest.raises(ValueError, match="只支持 DPO / ORPO"):
            pref.create_preference_trainer(config, model=None, tokenizer=None, train_dataset=None)

    def test_missing_trl_gives_actionable_hint(self, monkeypatch):
        import builtins

        config = Config("dummy", finetuning_method=FinetuningMethod.DPO)
        real_import = builtins.__import__

        def blocked(name, *args, **kwargs):
            if name == "trl":
                raise ImportError("blocked for test")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", blocked)
        with pytest.raises(ImportError, match="trl>=0.8,<1"):
            pref.create_preference_trainer(config, model=None, tokenizer=None, train_dataset=None)

    def test_old_trl_without_orpo_trainer_is_detected(self, monkeypatch):
        import sys
        import types

        config = Config("dummy", finetuning_method=FinetuningMethod.ORPO)
        fake_trl = types.ModuleType("trl")
        fake_trl.__version__ = "0.7.11"
        fake_trl.DPOTrainer = object
        monkeypatch.setitem(sys.modules, "trl", fake_trl)
        with pytest.raises(ImportError, match="ORPO 需要 TRL >= 0.8"):
            pref.create_preference_trainer(config, model=None, tokenizer=None, train_dataset=None)

    def test_finetuner_rejects_non_preference_method(self):
        config = Config("dummy", finetuning_method=FinetuningMethod.LORA)
        with pytest.raises(ValueError, match="只支持 DPO / ORPO"):
            pref.PreferenceFinetuner(config)

# 数据集目录

本目录用于放置训练数据。**仓库的 `.gitignore` 忽略了 `*.jsonl / *.json / *.csv / *.parquet`**，
避免大文件进入版本库，因此示例数据需要本地生成：

```bash
python scripts/make_sample_data.py
# 默认生成 datasets/sample_instructions.jsonl（10 条中文指令样本）
```

## 支持的格式

| 格式 | 加载方式 | 说明 |
|---|---|---|
| JSONL | `DatasetLoader.load_from_jsonl(path)` | 每行一个样本，推荐 |
| JSON | `DatasetLoader.load_from_json(path)` | 数组形式 |
| CSV | `DatasetLoader.load_from_csv(path)` | 返回 DataFrame |
| Parquet | `DatasetLoader.load_from_parquet(path)` | 大样本更高效 |
| HuggingFace Hub | `DatasetLoader.load_from_hub(name)` | 需要 `datasets` |

## 指令微调样本字段

```json
{"instruction": "任务描述", "input": "可选的补充输入", "output": "期望输出"}
```

`input` 可为空字符串（纯指令场景）。字段缺失或文本为空的样本会被
`DataCleaner` 直接剔除，训练前建议先跑一遍清洗：

```python
from llm_finetuning import DataCleaner

cleaned, report = DataCleaner(min_length=10, fuzzy_dedup=True).clean(records)
print(report.summary())
```

## 偏好对齐样本字段（DPO / ORPO）

同样用 JSONL，但字段不同——同一 prompt 下给出一好一坏两个回答：

```json
{"prompt": "客户问贷款为什么被拒", "chosen": "依据征信与收入核验结果逐条说明，并给出补救路径", "rejected": "不批就是不批"}
```

`chosen` 与 `rejected` 完全相同的样本没有偏好信号，会被拒绝；空字段、缺字段、
非字符串字段也会连同行号一起报错。用 `load_preference_pairs` 一次性校验整个数据集：

```python
from llm_finetuning.methods import load_preference_pairs

pairs = load_preference_pairs("datasets/preferences.jsonl")
print(len(pairs))
```

注意这类数据**不能**走 `DataCleaner` 或引擎的 SFT 分词路径——那会把三个字段压成
单个 `text` / `input_ids`，TRL 就拿不到偏好信号了。

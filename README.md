# Named Entity Recognition on CoNLL-2003

Reproducible named entity recognition (NER) project for English CoNLL-2003. The project compares a BiLSTM-CRF baseline with BERT and RoBERTa token classification under one shared entity-level evaluation protocol.

![Model comparison](results/figures/model_comparison.png)

## Overview

- Task: sequence labeling for PER, ORG, LOC, and MISC entities.
- Dataset: English CoNLL-2003 with fixed train, validation, and test splits.
- Models: BiLSTM-CRF with GloVe embeddings, bert-base-cased, and roberta-base.
- Main metric: strict entity-level micro precision, recall, and F1.
- Inference: command-line extractor for arbitrary short English sentences.
- Analysis: per-entity F1, error categories, and saved model comparison tables.

## Results

Test-set results for seed 42:

| Model | Precision | Recall | F1 | PER | ORG | LOC | MISC |
|---|---:|---:|---:|---:|---:|---:|---:|
| BiLSTM-CRF | 0.8806 | 0.7079 | 0.7848 | 0.7128 | 0.7840 | 0.8570 | 0.7591 |
| BERT-base | 0.9037 | 0.9196 | 0.9116 | 0.9606 | 0.8945 | 0.9329 | 0.7937 |
| RoBERTa-base | 0.9115 | 0.9272 | 0.9193 | 0.9666 | 0.9039 | 0.9348 | 0.8138 |

### Main findings

1. RoBERTa achieves the best overall test F1 at 0.9193.
2. Transformer fine-tuning improves test F1 by 12.68 to 13.45 points over the BiLSTM-CRF baseline.
3. MISC is the weakest entity type for all three models.
4. The BiLSTM-CRF model is conservative and misses many entities, while Transformer errors are more balanced between boundaries, type confusions, and spurious predictions.
5. RoBERTa outperforms BERT on all four entity types, with the largest gain on MISC.

### Error counts

| Model | Boundary | Type confusion | Missed | Spurious |
|---|---:|---:|---:|---:|
| BiLSTM-CRF | 221 | 136 | 1293 | 185 |
| BERT-base | 83 | 226 | 145 | 244 |
| RoBERTa-base | 69 | 221 | 121 | 218 |

## Dataset

The project uses the English CoNLL-2003 dataset from Hugging Face:

```text
eriktks/conll2003
```

| Split | Sentences | Tokens |
|---|---:|---:|
| Train | 14,041 | 203,621 |
| Validation | 3,250 | 51,362 |
| Test | 3,453 | 46,435 |

Raw data, full prediction dumps, model weights, and Hugging Face caches are excluded from Git.

## Setup

Use Python 3.11 and a CUDA-capable PyTorch installation.

```powershell
conda env create -f environment.yml
conda activate ner-conll03
python -m pip install -e . --no-deps
python -m pytest -q
```

Set project-local caches before downloading data or models:

```powershell
$env:HF_HOME = "$PWD/.cache/huggingface"
$env:GENSIM_DATA_DIR = "$PWD/.cache/gensim"
```

## Reproduce

### 1. Validate the dataset

```powershell
python scripts/inspect_data.py --cache-dir ".cache/huggingface" --output "results/metrics/data_stats.json"
```

### 2. Prepare GloVe embeddings

```powershell
python scripts/prepare_embeddings.py --cache-dir ".cache/huggingface" --output "artifacts/embeddings/glove_wiki_100.pt"
```

The prepared matrix covers 88.93 percent of the 23,623 non-special vocabulary items.

### 3. Train BiLSTM-CRF

```powershell
python -m ner.train_bilstm --config configs/bilstm_crf.yaml
```

### 4. Train BERT and RoBERTa

```powershell
python -m ner.train_transformer --config configs/bert_base.yaml --run-name bert_base_seed42
```

```powershell
python -m ner.train_transformer --config configs/roberta_base.yaml --run-name roberta_base_seed42
```

## Command-line inference

The best model is RoBERTa. Run:

```powershell
ner-predict --model-dir "artifacts/transformers/roberta_base_seed42/final_model" --text "Steve Jobs founded Apple in California."
```

Example output:

```text
{"tokens": ["Steve", "Jobs", "founded", "Apple", "in", "California", "."], "entities": [{"type": "PER", "start": 0, "end": 2, "text": "Steve Jobs"}, {"type": "ORG", "start": 3, "end": 4, "text": "Apple"}, {"type": "LOC", "start": 5, "end": 6, "text": "California"}]}
```

Interactive input is available by omitting `--text`.

## Project structure

```text
configs/                 Experiment configuration files
results/
  analysis/              Per-model entity metrics and error samples
  figures/               Generated comparison figures
  metrics/               Metrics, tables, and dataset statistics
scripts/                 Data, embedding, analysis, and summary scripts
src/ner/
  baseline_data.py       BiLSTM vocabulary and dataset pipeline
  data.py                CoNLL-2003 loading and validation
  error_analysis.py      Error categorization logic
  labels.py              BIO to entity-span conversion
  metrics.py             Strict entity-level evaluation
  predict.py             Command-line inference
  token_alignment.py     Word/subword alignment
  train_bilstm.py        BiLSTM-CRF training
  train_transformer.py   Transformer fine-tuning
  transformer_eval.py    Trainer metric adapter
tests/                   Unit tests
```

## Evaluation protocol

- Main metric: strict entity-level micro F1.
- An entity is correct only when its type and both span boundaries match.
- BIO tags are converted to spans before comparison.
- Transformer continuation subwords and special tokens use label `-100`.
- Predictions are restored to one label per original word before span extraction.
- The test split is used only after validation-based model selection.

Regenerate per-model analysis:

```powershell
python scripts/analyze_predictions.py --predictions "results/predictions/bilstm_crf_seed42_test.jsonl" --output "results/analysis/bilstm_crf_seed42.json"
```

```powershell
python scripts/analyze_predictions.py --predictions "artifacts/transformers/bert_base_seed42/test_predictions.npz" --output "results/analysis/bert_base_seed42.json"
```

```powershell
python scripts/analyze_predictions.py --predictions "artifacts/transformers/roberta_base_seed42/test_predictions.npz" --output "results/analysis/roberta_base_seed42.json"
```

Regenerate the comparison table and figure:

```powershell
python scripts/make_summary.py
```

## Limitations

- Main experiments use one random seed. Multi-seed runs and confidence intervals remain future work.
- Subword tokenization expands a small number of long sentences beyond 128 tokens. At most 7 of 20,744 sentences per tokenizer were truncated. The effect is small but should be removed in a final production version.
- Error categories use a deterministic overlap-based heuristic.
- The project studies only English news text from CoNLL-2003.
- Low-resource fine-tuning and zero/few-shot LLM extraction are not included in the current critical path.

## Future work

- Repeat all core experiments with seeds 42, 43, and 44.
- Evaluate BERT and RoBERTa at 1 percent and 10 percent of the training data.
- Add bootstrap confidence intervals for F1.
- Increase tokenizer maximum length to cover all sentences.
- Compare with DeBERTa or a small instruction-tuned extraction model.

## References

- Tjong Kim Sang and De Meulder. Introduction to the CoNLL-2003 Shared Task.
- Devlin et al. BERT: Pre-training of Deep Bidirectional Transformers.
- Liu et al. RoBERTa: A Robustly Optimized BERT Pretraining Approach.
- Pennington et al. GloVe: Global Vectors for Word Representation.

## Course project

The final report is available at `reports/final_report.md`.

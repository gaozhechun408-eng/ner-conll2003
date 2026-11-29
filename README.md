# Named Entity Recognition on CoNLL-2003

Named entity recognition (NER) on English CoNLL-2003. The project compares a supervised HMM, sparse logistic regression, BiLSTM-CRF, BERT, and RoBERTa using exact entity-span matching. The CPU experiments add document-grouped cross-validation, a controlled feature ablation, and a PCA study of entity surfaces.

![Model comparison](results/figures/model_comparison.png)

## Overview

- Task: sequence labeling for PER, ORG, LOC, and MISC entities.
- Dataset: English CoNLL-2003 with fixed train, validation, and test splits.
- Models: supervised HMM, sparse logistic regression, BiLSTM-CRF with GloVe, BERT-base-cased, and RoBERTa-base.
- Main metric: strict entity-level micro precision, recall, and F1.
- Inference: command-line extractor for arbitrary short English sentences.
- Analysis: per-entity F1, error categories, and saved model comparison tables.

## Results

### CPU experiments

The new CPU experiments evaluate all 5,648 gold test entities. Hyperparameters are selected with three train-only folds grouped by document.

| Model | Validation F1 | Test F1 | Test recall |
|---|---:|---:|---:|
| Supervised HMM | 77.55 | 71.60 | 70.84% |
| Logistic regression, lexical | 73.72 | 63.11 | 55.01% |
| Logistic regression, expanded | 83.92 | 75.13 | 78.19% |

At the same regularization strength and training split, the expanded logistic features improve test F1 by 12.02 points. Recall on entity surfaces absent from training rises from 25.04% to 61.72%. See `results/metrics/classical_experiments.json` for folds, per-type metrics, and novelty slices.

### Archived neural runs

Test results from the original seed-42 runs. Transformer tokenization used a 128-subword limit. The archived gold counts were 5,648 for BiLSTM-CRF, 5,644 for BERT, and 5,645 for RoBERTa. The numbers remain in the repository for provenance. Fresh runs should cover all 5,648 test entities.

| Model | Precision | Recall | F1 | PER | ORG | LOC | MISC |
|---|---:|---:|---:|---:|---:|---:|---:|
| BiLSTM-CRF | 0.8806 | 0.7079 | 0.7848 | 0.7128 | 0.7840 | 0.8570 | 0.7591 |
| BERT-base | 0.9037 | 0.9196 | 0.9116 | 0.9606 | 0.8945 | 0.9329 | 0.7937 |
| RoBERTa-base | 0.9115 | 0.9272 | 0.9193 | 0.9666 | 0.9039 | 0.9348 | 0.8138 |

### Main findings

1. RoBERTa achieves the best overall test F1 at 0.9193.
2. The Transformer configurations lead the archived BiLSTM-CRF by 12.68 to 13.45 F1 points, with much higher recall.
3. PER is the weakest class for the BiLSTM-CRF. MISC is the weakest class for both Transformers.
4. Both Transformers show fewer misses and boundary errors, alongside more type confusions and spurious predictions.
5. RoBERTa leads BERT by 0.77 F1 points in this run. The single seed and slightly different gold coverage limit the precision of the comparison.

### Error counts

| Model | Boundary | Type confusion | Missed | Spurious |
|---|---:|---:|---:|---:|
| BiLSTM-CRF | 221 | 136 | 1293 | 185 |
| BERT-base | 83 | 226 | 145 | 244 |
| RoBERTa-base | 69 | 221 | 121 | 218 |

## Dataset

The project uses the English CoNLL-2003 dataset from Hugging Face:

[eriktks/conll2003](https://huggingface.co/datasets/eriktks/conll2003) is the default download. The loader uses the [pinned Parquet revision](https://huggingface.co/datasets/eriktks/conll2003/tree/e8237f8875e4ecf7f60b07ae49691b85cf893410/conll2003) and downloads automatically into `.cache/huggingface/` when the commands below are run from the repository root.

| Split | Sentences | Tokens |
|---|---:|---:|
| Train | 14,041 | 203,621 |
| Validation | 3,250 | 51,362 |
| Test | 3,453 | 46,435 |

Raw data, full prediction dumps, model weights, and Hugging Face caches are excluded from Git.

### Local data alternative

If you have the original four-column English files, put them in the following locations. A public copy of the four-column split files is linked in the [CoNLL-2003 mirror](https://github.com/autoih/conll2003/tree/master/CoNLL-2003). The commands below expect the original file names.

```text
data/raw/eng.train
data/raw/eng.testa
data/raw/eng.testb
```

After installing the project, convert the data as follows. The converter preserves document boundaries and normalizes the annotation to IOB2.

```powershell
python scripts/prepare_conll_files.py --input-dir data/raw --output-dir data/processed
```

It creates `data/processed/train.jsonl`, `data/processed/validation.jsonl`, and `data/processed/test.jsonl`. The project ZIP does not contain those files. The supplied experiment outputs use this conversion and match the archived split sizes, token counts, and all BIO class counts.

## Run the CPU experiments and figures

A fresh CPU-only environment is sufficient for classical experiments, conversion, and plotting. From the project root with Python 3.11:

```powershell
python -m pip install -e . --no-deps
python -m pip install "numpy<2" scikit-learn matplotlib
python scripts/run_classical_experiments.py --data-dir data/processed
python scripts/analyze_corpus.py --data-dir data/processed
python scripts/plot_archived_errors.py
```

To use Hugging Face instead, install `datasets==3.6.0` and omit `--data-dir`. Use the local conversion to reproduce the reported document-grouped folds exactly. The HMM uses smoothing and Viterbi decoding. Logistic regression uses sparse token context and shares the same selected C across both feature sets for the ablation.

Results are written to `results/metrics/` and figures to `results/figures/`. The revised report explains the cross-validation protocol, feature ablation, and training-only PCA fit.

## Set up neural model training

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

## Run neural model training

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
python -m ner.train_bilstm --config configs/bilstm_crf.yaml --run-name bilstm_crf_packed_seed42
```

### 4. Train BERT and RoBERTa

```powershell
python -m ner.train_transformer --config configs/bert_base.yaml --run-name bert_base_full_seed42
```

```powershell
python -m ner.train_transformer --config configs/roberta_base.yaml --run-name roberta_base_full_seed42
```

A fresh Transformer run uses a 256-piece input limit and stops if that limit would omit any original word. Its test evaluator checks full original-word and BIO-label coverage. The new run names preserve the archived metrics.

If you already have either archived Transformer checkpoint, this command rescores it on the full test coverage without retraining. For RoBERTa, substitute its config and checkpoint directory.

```powershell
python -m ner.train_transformer --config configs/bert_base.yaml --evaluate-checkpoint artifacts/transformers/bert_base_seed42/final_model
```

The evaluation-only mode saves separate `_full_eval` outputs. To compare BiLSTM-CRF with randomly initialized word embeddings using the same model and training settings:

```powershell
python -m ner.train_bilstm --config configs/bilstm_crf.yaml --no-pretrained-embeddings --run-name bilstm_crf_packed_random_seed42
```

## Command-line inference

The best model is RoBERTa. Run:

```powershell
ner-predict --model-dir "artifacts/transformers/roberta_base_full_seed42/final_model" --text "Steve Jobs founded Apple in California."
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

Analyze fresh predictions with the matching run names. For the three default commands above:

```powershell
python scripts/analyze_predictions.py --predictions "results/predictions/bilstm_crf_packed_seed42_test.jsonl" --output "results/analysis/bilstm_crf_packed_seed42.json"
```

```powershell
python scripts/analyze_predictions.py --predictions "artifacts/transformers/bert_base_full_seed42/test_predictions.npz" --output "results/analysis/bert_base_full_seed42.json"
```

```powershell
python scripts/analyze_predictions.py --predictions "artifacts/transformers/roberta_base_full_seed42/test_predictions.npz" --output "results/analysis/roberta_base_full_seed42.json"
```

Regenerate the archived comparison table and figure:

```powershell
python scripts/make_summary.py
```

## Limitations

- Archived neural experiments use one random seed. Multi-seed runs and uncertainty intervals remain future work.
- The archived 128-subword runs lost a few test entities. Use the updated coverage checks and report the rerun separately.
- Error categories use a deterministic overlap-based heuristic.
- The project studies only English news text from CoNLL-2003.
- Low-resource fine-tuning and zero/few-shot LLM extraction are not included in the current critical path.

## Future work

- Repeat all core experiments with seeds 42, 43, and 44.
- Evaluate BERT and RoBERTa at 1 percent and 10 percent of the training data.
- Add bootstrap confidence intervals for F1.
- Regenerate the neural score tables from checkpoints or freshly trained models after verifying full coverage.
- Compare with DeBERTa or a small instruction-tuned extraction model.

## References

- Tjong Kim Sang and De Meulder. Introduction to the CoNLL-2003 Shared Task.
- Devlin et al. BERT: Pre-training of Deep Bidirectional Transformers.
- Liu et al. RoBERTa: A Robustly Optimized BERT Pretraining Approach.
- Pennington et al. GloVe: Global Vectors for Word Representation.

## Course project

Read the [final report PDF](reports/final_report.pdf) or its [Markdown source](reports/final_report.md).

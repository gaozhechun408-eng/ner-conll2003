# Named Entity Recognition on CoNLL-2003

CS5489 Machine Learning - Course Project - Group 95

**Zhechun GAO and Qiyan ZHANG**

## Abstract

We compare several sequence and token-classification models on English CoNLL-2003. The CPU experiments use document-grouped cross-validation to tune a supervised HMM and sparse logistic regression. With the classifier held fixed, adding orthographic features raises test F1 from 63.11 to 75.13; the HMM reaches 71.60. We also use training-only PCA to examine whether character features separate entity types. The BiLSTM-CRF, BERT and RoBERTa results are kept as earlier neural runs, with their smaller gold coverage noted.

## 1. Task and data

Named entity recognition identifies the span and type of a mention in text. We predict BIO tags for person (PER), organization (ORG), location (LOC) and miscellaneous (MISC) entities.

The CPU experiments ask how much lexical context helps when each token is classified independently, and whether a sequence model can recover information that those local decisions miss. We then compare the remaining errors across model families.

| Official split | Documents | Sentences | Tokens | Gold entities |
|---|---:|---:|---:|---:|
| Train | 946 | 14,041 | 203,621 | 23,499 |
| Validation | 216 | 3,250 | 51,362 | 5,942 |
| Test | 231 | 3,453 | 46,435 | 5,648 |

The new experiments read the four-column English CoNLL-2003 files, retain document boundaries, and normalize NER tags to IOB2. Every split matches the original sentence, token and per-label BIO totals. We use tokens and NER labels. POS and chunk annotations are unused.

![Data diagnostics](../results/figures/data_diagnostics.png)

## 2. Representation and model design

### 2.1 Supervised HMM with BIO Viterbi decoding

The HMM estimates transition and emission probabilities from labeled sentences. Illegal BIO transitions are masked during Viterbi decoding. Rare tokens are mapped to shape signatures so that names with similar forms can share statistics. The model has little context beyond the current token and its shape, which makes it a useful check on how far transitions alone can go.

### 2.2 Sparse logistic regression with a fixed-model ablation

The base representation uses the lowercased current token and its lowercased left and right neighbors. The expanded representation adds capitalization, word shape, affixes and numeric patterns. These features are useful for names that do not appear in training but have familiar forms, such as capitalized surnames or hyphenated descriptions. Both variants use the same classifier, training split and regularization strength.

### 2.3 Neural models in the archived experiments

The BiLSTM-CRF uses 100-dimensional GloVe vectors, a bidirectional LSTM and a CRF layer. It serves as the recurrent sequence baseline. BERT-base-cased and RoBERTa-base are fine-tuned with a token-classification head. Both Transformer runs use the same schedule and data splits. The comparison is descriptive rather than a controlled test of pretraining because their tokenizers and pretrained checkpoints differ.

| Archived setup | BiLSTM-CRF | BERT / RoBERTa |
|---|---|---|
| Initialization | GloVe Wiki Gigaword, 100 dimensions | Pretrained base checkpoints |
| Optimizer | AdamW, learning rate 0.001 | AdamW, learning rate 0.00002 |
| Training | Dropout 0.3, batch 32, patience 5 | Batch 8, accumulation 2, up to 4 epochs |
| Model selection | Highest official validation F1 | Highest official validation F1 |
| Seed | 42 | 42 |

## 3. Evaluation protocol

The primary metric is strict entity-level micro F1. A prediction is correct when the entity type and both span boundaries match. Precision divides correct predictions by predicted spans. Recall divides correct predictions by gold spans. We convert BIO tags back to original word spans before scoring. In the Transformer pipeline, we score the first piece of each word and mask continuation pieces and special tokens.

For the CPU models, tuning uses three folds within the official training split, grouped by document. Feature extraction that learns a vocabulary and every model fit stay within the training portion of each fold. We use mean held-out fold F1 for selection. The logistic setting is chosen by the average of both representation-level CV means. The selected setting is then refit on the full training split. Official validation and test are scored after this refit.

## 4. Cross-validation and feature ablation

The held-out folds contain 314, 316 and 316 documents, with 4,679, 4,681 and 4,681 sentences respectively. The table reports F1 in points and the sample standard deviation across the three folds.

| Model and features | Setting | Fold 1 | Fold 2 | Fold 3 | Mean ± SD |
|---|---|---:|---:|---:|---:|
| HMM | Min. frequency 2 | 74.22 | 72.25 | 75.02 | **73.83 ± 1.42** |
| HMM | Min. frequency 5 | 68.40 | 67.14 | 71.07 | 68.87 ± 2.01 |
| HMM | Min. frequency 10 | 62.00 | 60.44 | 63.10 | 61.85 ± 1.34 |
| Logistic, lexical | C = 0.5 | 59.86 | 58.83 | 60.82 | 59.84 ± 1.00 |
| Logistic, lexical | C = 2 | 70.78 | 68.77 | 71.45 | **70.33 ± 1.39** |
| Logistic, expanded | C = 0.5 | 77.23 | 75.73 | 77.98 | 76.98 ± 1.15 |
| Logistic, expanded | C = 2 | 80.29 | 78.17 | 80.91 | **79.79 ± 1.44** |

The HMM selects a minimum count of 2, which keeps more lexical emissions. Both logistic variants use C = 2.

| Model and features | Dev F1 | Test precision | Test recall | Test F1 |
|---|---:|---:|---:|---:|
| HMM with BIO constraints | 77.55 | 72.38 | 70.84 | 71.60 |
| Logistic, lexical | 73.72 | 74.01 | 55.01 | 63.11 |
| Logistic, expanded | 83.92 | 72.31 | 78.19 | **75.13** |

The expanded feature set improves every fold and remains better on test. With the model and C held fixed, test F1 increases by 12.02 points, mainly from recall (+23.18 points); precision falls by 1.70 points. PER improves from 52.31 to 76.63 F1, while ORG remains the weakest class at 65.04 F1. Because shape and affix features were added together, the experiment measures their combined effect rather than separate contributions.

## 5. Data profile and surface novelty

The O tag accounts for 83.28% of training tokens. Entity results therefore use span F1 as the headline metric. MISC contributes only 14.63% of train entities and 12.43% of test entities. Reporting per-type results makes a weak MISC result visible even when the aggregate improves.

The test split has more case-sensitive OOV token occurrences than validation (12.18% vs. 8.36%). The difference is larger for case-folded, whole-entity surfaces (44.26% vs. 30.55% unseen). In test, 84.72% of PER occurrences have a surface absent from train, compared with 15.23% for LOC.

These differences suggest that surface familiarity may be more important on test than on validation. The archived Transformer predictions do not cover every entity, so we cannot test that relationship reliably for the neural models. For the CPU models, we split test entities by whether their case-folded surface appeared in training. The expanded logistic representation raises recall from 78.81% to 91.26% on seen surfaces and from 25.04% to 61.72% on unseen surfaces. These counts use exact span and type matches.

## 6. Archived neural results and error analysis

The neural results below come from the original seed-42 runs. Their gold support differs slightly because the 128-subword limit removed the end of a few long sentences. We keep the original values and report the gold counts alongside them. Fresh runs should use the updated full-coverage setting.

| Model | Precision | Recall | F1 | PER F1 | ORG F1 | LOC F1 | MISC F1 | Gold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BiLSTM-CRF | 88.06 | 70.79 | 78.48 | 71.28 | 78.40 | 85.70 | 75.91 | 5,648 |
| BERT-base | 90.37 | 91.96 | 91.16 | 96.06 | 89.45 | 93.29 | 79.37 | 5,644 |
| RoBERTa-base | 91.15 | 92.72 | 91.93 | 96.66 | 90.39 | 93.48 | 81.38 | 5,645 |

The archived Transformer runs have much higher recall and fewer misses than BiLSTM-CRF. PER is the weakest class for BiLSTM-CRF (71.28 F1, 59.18 recall). MISC is the weakest class for both Transformers. RoBERTa leads BERT by 0.77 F1 points in this run. Architecture, tokenization and training recipe changed together with the pretrained representation, so the results compare full systems.

![Archived neural error counts](../results/figures/archived_error_composition.png)

Both Transformers reduce missed spans (1,293 to 145 and 121) and boundary errors (221 to 83 and 69). Type confusions (136 to 226 and 221) and spurious predictions (185 to 244 and 218) increase.

All three models shorten 1995 World Cup to World Cup. RoBERTa also labels CHINA as LOC in a sports headline where the gold type is PER. That prediction is plausible from the local sports context, but the gold label assigns PER.

## 7. What PCA reveals about entity surfaces

We fit a character 2-4-gram TF-IDF representation and a two-component PCA to 7,620 unique training entity surfaces. The validation set contains 520 surfaces that do not occur in training, with 130 sampled from each type. The vectorizer and PCA use only training strings. The plot shows whether spelling alone is enough to separate entity types.

![Entity surface PCA](../results/figures/entity_surface_pca.png)

Class silhouette is -0.011 in the original space and -0.081 after projection. The two components explain 2.33% of training variance, and 38 validation surfaces have no retained n-grams. Character form alone therefore provides limited class separation.

## 8. Conclusions and limitations

The fixed-classifier comparison shows that orthographic cues recover many entities missed by lexical context alone. The HMM falls between the two logistic variants. The neural runs are based on one seed and slightly different gold coverage, so the small BERT-RoBERTa gap should not be treated as stable. Further runs should use full coverage and additional seeds.

The experiments cover English newswire only. Generalization to other domains or languages remains open.

### References

1. Tjong Kim Sang and De Meulder. Introduction to the CoNLL-2003 Shared Task: Language-Independent Named Entity Recognition. 2003.
2. Devlin et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. 2019.
3. Liu et al. RoBERTa: A Robustly Optimized BERT Pretraining Approach. 2019.
4. Pennington et al. GloVe: Global Vectors for Word Representation. 2014.

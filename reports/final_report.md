# Named Entity Recognition on CoNLL-2003

CS5489 Machine Learning · Course Project · Group 95

**Zhechun GAO and Qiyan ZHANG**

## Abstract

We compare sequence and token classification approaches to English named entity recognition on CoNLL-2003. New experiments tune a supervised hidden Markov model (HMM) and sparse logistic regression by document-grouped cross-validation, and isolate the contribution of orthographic features at a fixed classifier setting. Test F1 rises from **63.11 to 75.13** with the richer representation, and the HMM reaches **71.60**. We also analyze character representations with training-fit PCA. Archived BiLSTM-CRF, BERT and RoBERTa results provide a neural comparison, with their original evaluation coverage reported explicitly.

## 1. Task and data

Named entity recognition identifies the span and type of a mention in text. We predict BIO tags for **person (PER), organization (ORG), location (LOC)** and **miscellaneous (MISC)** entities. Our questions are whether lexical cues help independent token decisions, what a sequence model captures that those decisions miss, and which failure modes persist across model families.

| Official split | Documents | Sentences | Tokens | Gold entities |
|---|---:|---:|---:|---:|
| Train | 946 | 14,041 | 203,621 | 23,499 |
| Validation | 216 | 3,250 | 51,362 | 5,942 |
| Test | 231 | 3,453 | 46,435 | 5,648 |

The new experiments read the four-column English CoNLL-2003 files, retain document boundaries, and normalize NER tags to IOB2. Every split matches the original sentence, token and per-label BIO totals. We use tokens and NER labels. POS and chunk annotations are unused.

![Data diagnostics](../results/figures/data_diagnostics.png)

*Figure 1. Entity class makeup and token or entity novelty across the official splits. OOV uses case-sensitive token occurrences. Unseen entity occurrences use case-folded full mention strings.*

<!-- pagebreak -->

## 2. Representation and model design

### 2.1 Supervised HMM with BIO Viterbi decoding

The HMM estimates transition and emission probabilities from labeled sentences. A BIO mask removes illegal transitions, and Viterbi decoding chooses the best legal tag sequence. Rare tokens are mapped to shape signatures, so unknown names can share evidence with training tokens. This tests how a transition-aware model performs with little context beyond the token and its shape.

### 2.2 Sparse logistic regression with a fixed-model ablation

The base feature set records the current lowercased token and its lowercased left and right neighbors. The expanded representation adds spelling and orthographic cues, including capitalization, word shape, affixes and numeric patterns. These cues can generalize to unseen words because forms such as capitalized surnames and hyphenated descriptors recur across documents. Both variants use the same classifier, training data and regularization. A shared regularization strength makes the test difference interpretable as a feature-set comparison under that experimental setting.

### 2.3 Neural models in the archived experiments

The BiLSTM-CRF uses pretrained 100-dimensional GloVe embeddings, a bidirectional LSTM and a CRF that learns adjacent tag preferences. It provides a recurrent sequence baseline. BERT-base-cased and RoBERTa-base fine-tune contextual representations using a token-classification head. We expected contextual inputs to help recognize entities whose surface forms are unseen or ambiguous. Keeping the fine-tuning recipe close makes BERT and RoBERTa a useful descriptive comparison, although their tokenizers and pretrained checkpoints also differ.

| Archived setup | BiLSTM-CRF | BERT / RoBERTa |
|---|---|---|
| Initialization | GloVe Wiki Gigaword, 100 dimensions | Pretrained base checkpoints |
| Optimizer | AdamW, learning rate 0.001 | AdamW, learning rate 0.00002 |
| Training | Dropout 0.3, batch 32, patience 5 | Batch 8, accumulation 2, up to 4 epochs |
| Model selection | Highest official validation F1 | Highest official validation F1 |
| Seed | 42 | 42 |

## 3. Evaluation protocol

The primary metric is **strict entity-level micro F1**. A prediction is correct when the entity type and both span boundaries match. Precision divides correct predictions by predicted spans. Recall divides correct predictions by gold spans. We convert BIO tags back to original word spans before scoring. In the Transformer pipeline, we score the first piece of each word and mask continuation pieces and special tokens.

For the CPU models, tuning uses three folds within official train, grouped by document. Feature extraction that learns a vocabulary and every model fit stay within the training portion of each fold. We use mean held-out fold F1 for selection. The logistic setting is picked by the average of both representation-level CV means. After selection, each configuration is refit once on official train. Official validation and test are then scored with the locked settings. Test labels play no part in parameter selection.

<!-- pagebreak -->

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

The HMM selects a minimum count of 2, preserving more lexical emissions. Both logistic variants use C = 2. The gain from expanded features appears in every fold and persists on the held-out test set.

| Model and features | Dev F1 | Test precision | Test recall | Test F1 |
|---|---:|---:|---:|---:|
| HMM with BIO constraints | 77.55 | 72.38 | 70.84 | 71.60 |
| Logistic, lexical | 73.72 | 74.01 | 55.01 | 63.11 |
| Logistic, expanded | 83.92 | 72.31 | 78.19 | **75.13** |

At fixed model and C, the richer feature set gives **+12.02 test F1 points**, with a 23.18-point recall increase and a 1.70-point precision decrease. PER improves from **52.31 to 76.63 F1**. ORG remains the weakest class of the expanded model at **65.04 F1**. The feature additions were evaluated jointly, so this experiment estimates their combined effect.

## 5. Data profile and surface novelty

The O tag accounts for **83.28%** of training tokens. Entity results therefore use span F1 as the headline metric. MISC contributes only **14.63%** of train entities and **12.43%** of test entities. Reporting per-type results makes a weak MISC result visible even when the aggregate improves.

The test split has more case-sensitive OOV token occurrences than validation (**12.18% vs. 8.36%**). The difference is larger for case-folded, whole-entity surfaces (**44.26% vs. 30.55%** unseen). In test, **84.72%** of PER occurrences have a surface absent from train, compared with **15.23%** for LOC. This suggests a reason to test how strongly each representation depends on surface familiarity. The archived neural summaries lack the complete predictions needed to establish a recall-by-novelty relationship there.

Of the 5,648 test entities, 3,148 have a case-folded surface seen in training and 2,500 are unseen. The expanded logistic representation raises recall from **78.81% to 91.26%** on seen surfaces and from **25.04% to 61.72%** on unseen surfaces. This is 917 additional exact matches on unseen entities and 392 on seen entities. Both the boundary and type must match. It is a direct test of the generalization hypothesis for our CPU feature comparison.

<!-- pagebreak -->

## 6. Archived neural results and error analysis

These are the original seed-42 runs. Their gold support differs by a few entities because the archived Transformer runs truncated long wordpiece sequences at 128 pieces. The CPU experiments score all 5,648 test entities. The neural values below preserve their original provenance.

| Model | Precision | Recall | F1 | PER F1 | ORG F1 | LOC F1 | MISC F1 | Gold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BiLSTM-CRF | 88.06 | 70.79 | 78.48 | 71.28 | 78.40 | 85.70 | 75.91 | 5,648 |
| BERT-base | 90.37 | 91.96 | 91.16 | 96.06 | 89.45 | 93.29 | 79.37 | 5,644 |
| RoBERTa-base | 91.15 | 92.72 | 91.93 | 96.66 | 90.39 | 93.48 | 81.38 | 5,645 |

The archived Transformer runs have much higher recall and fewer misses than BiLSTM-CRF. PER is the weakest class for BiLSTM-CRF (71.28 F1, 59.18 recall). MISC is the weakest class for both Transformers. RoBERTa leads BERT by 0.77 F1 points in this run. Architecture, tokenization and training recipe changed together with the pretrained representation. The results compare full systems and leave the isolated contribution of pretraining unmeasured.

![Archived neural error counts](../results/figures/archived_error_composition.png)

*Figure 2. Counts from a shared overlap-based error heuristic. Gold support is displayed beside each model. The categories are descriptive and may depend on how overlapping spans are paired.*

Both Transformers reduce missed spans (1,293 to 145 and 121) and boundary errors (221 to 83 and 69). Type confusions (136 to 226 and 221) and spurious predictions (185 to 244 and 218) increase. For example, all three models returned **World Cup** for the annotated **1995 World Cup**. RoBERTa also interpreted a sports-context **CHINA** as LOC where the annotation says PER. The former is a concrete boundary miss. The latter illustrates the value of reviewing ambiguous gold labels.

<!-- pagebreak -->

## 7. What PCA reveals about entity surfaces

We fit TF-IDF with up to 512 character 2–4-gram features and two-component PCA on **7,620 unique training entity surfaces**. We project **520 unique validation surfaces absent from train**, with 130 per entity type. Class labels guide sampling and visualization. The vectorizer and PCA fit use only strings from train. This diagnostic asks whether spelling alone separates the four entity classes.

![Entity surface PCA](../results/figures/entity_surface_pca.png)

*Figure 3. Training-fit PCA of balanced, unseen validation surfaces. Each panel highlights one gold type and shows the others in gray. The two components explain 2.33% of training variance.*

The class silhouette was **-0.011** before projection and **-0.081** in two dimensions. Of the validation surfaces, 38 had no retained n-grams. The weak separation in the original space and low variance retained in two dimensions limit what we can infer from the plot. The result supports using spelling cues alongside sentence context. Contextual embeddings are outside this diagnostic.

## 8. Conclusions and limitations

The fixed-classifier ablation shows that orthographic cues recover many entities that sparse lexical context misses. The HMM reaches a test F1 between the two logistic variants. The archived neural runs use a single seed and slightly different gold coverage. A full-coverage checkpoint rerun and additional seeds would clarify whether the small BERT–RoBERTa gap is stable. The experiments cover English newswire, so generalization to other domains or languages remains open.

### References

Tjong Kim Sang, E. F. and De Meulder, F. (2003). [Introduction to the CoNLL-2003 Shared Task](https://aclanthology.org/W03-0419/).

Pennington, J., Socher, R. and Manning, C. D. (2014). [GloVe: Global Vectors for Word Representation](https://aclanthology.org/D14-1162/).

Devlin, J. et al. (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/).

Liu, Y. et al. (2019). [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692/).

# Named Entity Recognition on CoNLL-2003

Course Project Group 95

Zhechun GAO, Qiyan ZHANG

## Abstract

This project studies named entity recognition (NER) as a token-level sequence labeling problem on the English CoNLL-2003 dataset. We compare a BiLSTM-CRF baseline with two fine-tuned pretrained Transformers, BERT-base and RoBERTa-base. All models share the same data splits, BIO label mapping, word alignment, and strict entity-level evaluation. RoBERTa achieves the best test micro F1 at 91.93, followed by BERT at 91.16 and BiLSTM-CRF at 78.48. Beyond aggregate scores, we report per-entity performance and categorize errors into boundary, type-confusion, missed, and spurious predictions. The results show that pretraining provides a large gain, especially for recognizing person and location names, while MISC remains the most difficult entity type.

## 1. Introduction

Named entity recognition identifies mentions of people, organizations, locations, and other named objects in text. It is a fundamental information extraction task and is naturally formulated as sequence labeling, where each input token receives a BIO tag. A system must identify both the entity boundary and its semantic type.

The project asks two main questions:

1. How much does a pretrained Transformer improve strict entity-level F1 over a neural sequence-labeling baseline?
2. Do the models make different kinds of mistakes, particularly in boundaries, entity types, and missed mentions?

We use CoNLL-2003 English and compare three models under one evaluation protocol. The contribution of the project is a complete reproducible pipeline containing data validation, label conversion, model training, entity-level evaluation, error analysis, and command-line extraction.

## 2. Data

We use the English CoNLL-2003 dataset available as `eriktks/conll2003` on Hugging Face. The dataset contains four entity types: person (PER), organization (ORG), location (LOC), and miscellaneous (MISC).

| Split | Sentences | Tokens | Entities |
|---|---:|---:|---:|
| Train | 14,041 | 203,621 | 23,499 |
| Validation | 3,250 | 51,362 | 5,942 |
| Test | 3,453 | 46,435 | 5,648 |

The training data are strongly dominated by the O tag. The valid BIO label order is O, B-PER, I-PER, B-ORG, I-ORG, B-LOC, I-LOC, B-MISC, and I-MISC. The training split has 169,578 O tags, compared with 23,499 entities across the four named types.

Test tokens have a higher out-of-vocabulary rate than validation tokens. Using the training vocabulary, the OOV rate is 8.36 percent on validation and 12.18 percent on test. This difference is one reason that test F1 is lower than validation F1 for all models.

## 3. Methods

### 3.1 Evaluation contract

The main metric is strict entity-level micro F1. BIO tags are first converted to spans. A predicted span counts as correct only when its start position, end position, and entity type all match the gold annotation. Token accuracy is reported only as a diagnostic.

For Transformers, subword continuation tokens and special tokens receive label -100. The first subword of each original word receives the word label. At inference, token predictions are mapped back to the first subword of each word. All models therefore produce one label sequence per original sentence.

### 3.2 BiLSTM-CRF

The baseline uses a word embedding layer, a bidirectional LSTM, and a conditional random field output layer. The CRF models dependencies between neighboring BIO labels and prevents many invalid label paths. The training vocabulary contains 23,625 items including padding and unknown tokens. GloVe Wiki Gigaword 100-dimensional vectors cover 88.93 percent of the non-special vocabulary.

The BiLSTM uses hidden size 256 per direction, dropout 0.3, batch size 32, AdamW with learning rate 0.001, gradient clipping 5.0, and early stopping with patience 5. The best checkpoint is selected by validation entity F1.

### 3.3 Pretrained Transformers

We fine-tune `bert-base-cased` and `roberta-base` as token-classification models with nine output labels. Both models use maximum length 128, training batch size 8, gradient accumulation 2, learning rate 2e-5, weight decay 0.01, warmup ratio 0.1, and 4 training epochs. Mixed-precision training is enabled on the RTX 3060 Laptop GPU.

The `is_split_into_words` tokenization mode is used for both tokenizers. RoBERTa is instantiated with `add_prefix_space=True` because pretokenized input is otherwise rejected. The best checkpoint is selected by validation micro F1, and the test split is evaluated after checkpoint selection.

## 4. Experimental setup

All experiments use seed 42 and the same train, validation, and test splits. The RTX 3060 Laptop GPU has 6 GB of memory. BiLSTM-CRF trained for 13 epochs and the best result came from epoch 8. BERT selected epoch 3 and RoBERTa selected epoch 4. Approximate training times were 7.8 minutes for BiLSTM-CRF, 15.8 minutes for BERT, and 8.9 minutes for RoBERTa.

We report strict entity-level precision, recall, and F1, together with F1 for each entity type. Error analysis uses the best checkpoint for each model and the same test sentences.

## 5. Results

![Model comparison](../results/figures/model_comparison.png)

| Model | Precision | Recall | F1 | PER | ORG | LOC | MISC |
|---|---:|---:|---:|---:|---:|---:|---:|
| BiLSTM-CRF | 0.8806 | 0.7079 | 0.7848 | 0.7128 | 0.7840 | 0.8570 | 0.7591 |
| BERT-base | 0.9037 | 0.9196 | 0.9116 | 0.9606 | 0.8945 | 0.9329 | 0.7937 |
| RoBERTa-base | 0.9115 | 0.9272 | 0.9193 | 0.9666 | 0.9039 | 0.9348 | 0.8138 |

RoBERTa has the best overall F1 and the best F1 for every entity type. BERT is 0.77 F1 points behind RoBERTa, while both Transformers are more than 12 F1 points ahead of BiLSTM-CRF.

The BiLSTM-CRF has high precision but much lower recall. It predicts 4,540 entities when 5,648 are present, and it correctly identifies 3,998. This pattern shows that the baseline is conservative and misses many valid mentions. Transformer recall is above 91 percent, which is the main source of their large overall improvement.

PER is the easiest type for the Transformers, with F1 above 96 percent. ORG is harder because organization names often have complex boundaries and overlap with locations or miscellaneous proper nouns. MISC is consistently the weakest type. It includes sports events, nationalities, and other expressions whose annotation depends strongly on context.

## 6. Error analysis

| Model | Boundary | Type confusion | Missed | Spurious |
|---|---:|---:|---:|---:|
| BiLSTM-CRF | 221 | 136 | 1293 | 185 |
| BERT-base | 83 | 226 | 145 | 244 |
| RoBERTa-base | 69 | 221 | 121 | 218 |

### 6.1 BiLSTM-CRF errors

The dominant baseline error is missed entities. For example, it misses JAPAN as a LOC mention in a football headline and also fails to detect several person names. Its boundary errors include reducing `Igor Shkvyrin` to `Igor`, showing that the model can detect a person but fail to extend the span correctly.

### 6.2 Transformer errors

BERT and RoBERTa still make boundary and type errors, but missed entities are much less frequent. Representative RoBERTa errors are:

- Boundary: gold `1995 World Cup` is predicted as `World Cup`.
- Type confusion: gold PER `CHINA` is predicted as LOC. This example is difficult because the same surface form can denote a country or a team depending on context.
- Missed: the person name `BOWYER` in a sports headline is not detected.
- Spurious: `ENGLISH` is predicted as MISC even though it is not annotated as an entity in that sentence.

The error distribution shows a qualitative difference between model families. The BiLSTM-CRF mainly suffers from low recall, while Transformer models trade many missed mentions for additional boundary and type errors. This does not mean the Transformer errors are harmless, but their overall net effect is much smaller.

## 7. Limitations

The main experiments use one random seed. The reported differences are consistent across entity types, but multi-seed estimates and confidence intervals are needed before making narrow claims about small model differences.

The maximum Transformer sequence length is 128. Subword tokenization causes at most 7 of 20,744 sentences per tokenizer to exceed this length. The affected suffixes were truncated, which slightly reduces the reported support count for BERT and RoBERTa. The effect is small, but the final production version should use a larger maximum length or sentence-window inference.

The error categories use a deterministic overlap-based heuristic. Some gold annotations are also ambiguous, as shown by the PER-versus-LOC example for `CHINA`. Manual review is required before treating every type confusion as a true model error.

The study covers English news text only and does not test cross-domain or multilingual transfer. Low-resource fine-tuning and prompt-based extraction are left for future work.

## 8. Conclusion

A complete and reproducible NER pipeline was built for CoNLL-2003. Under one strict entity-level evaluation protocol, pretrained Transformers substantially outperform the BiLSTM-CRF baseline. RoBERTa is the strongest model, reaching 91.93 test F1 and improving over the baseline by 13.45 points. Per-entity and error analysis show that the improvement is not uniform: PER is nearly saturated, MISC remains difficult, and the baseline and Transformer families fail in different ways.

Future work should repeat the comparison with three seeds, add confidence intervals, remove the small truncation issue, and evaluate low-resource training. A further comparison with DeBERTa or a small instruction-tuned model would test whether newer pretraining objectives provide additional gains.

## References

1. Tjong Kim Sang and De Meulder. Introduction to the CoNLL-2003 Shared Task. 2003.
2. Devlin et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. 2019.
3. Liu et al. RoBERTa: A Robustly Optimized BERT Pretraining Approach. 2019.
4. Pennington et al. GloVe: Global Vectors for Word Representation. 2014.

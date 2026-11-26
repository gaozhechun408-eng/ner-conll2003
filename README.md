# Named Entity Recognition on CoNLL-2003

Course project for English named entity recognition on the CoNLL-2003 dataset.

## Goal

Build a reproducible NER system that extracts PER, ORG, LOC, and MISC entity mentions, evaluates predictions with strict entity-level F1, and compares a BiLSTM-CRF baseline with pretrained Transformer models.

## Models

- BiLSTM-CRF
- bert-base-cased
- roberta-base

## Main Metric

Strict entity-level micro precision, recall, and F1.

## Project Status

- [x] Repository initialized
- [ ] Conda environment
- [ ] Data preparation
- [ ] Label conversion and evaluation
- [ ] BiLSTM-CRF baseline
- [ ] Transformer models
- [ ] Error analysis
- [ ] CLI and final report

## Dataset

The raw CoNLL-2003 data will not be committed to Git.

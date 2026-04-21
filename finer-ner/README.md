# Financial NER with FiNER-ORD

Fine-tunes a pretrained transformer (`bert-base-uncased` by default) on **FiNER-ORD** for token-level BIO tagging of financial entities (PER, LOC, ORG).

## Setup

```bash
cd finer-ner
pip install -r requirements.txt
```

## Run

```bash
python run.py
```

The script downloads `gtfintechlab/finer-ord` from the Hugging Face Hub, reconstructs sentences from token rows, aligns labels to subwords (`-100` on non-first subwords and specials), trains with AdamW + linear warmup/decay, early-stops on **validation entity-level F1** (seqeval), saves the best model under `outputs/checkpoints/`, then evaluates on the test split.

**Expected output:**

- Console logs with per-epoch train loss, validation loss, and validation entity F1.
- Training summary: best epoch, best validation F1, wall time.
- Test token-level accuracy and a **seqeval** `classification_report` (strict IOB2) printed to the console.
- `outputs/results/classification_report.txt` with the same report plus token accuracy.

## Dataset citation

```bibtex
@article{shah2024finerordfinancialnamedentity,
  title={FiNER-ORD: Financial Named Entity Recognition Open Research Dataset},
  author={Agam Shah and Abhinav Gullapalli and Ruchit Vithani and Mihir Parmar and Sudheer Chava},
  journal={arXiv preprint arXiv:2302.11157},
  year={2024}
}
```

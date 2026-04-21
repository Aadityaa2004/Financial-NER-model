"""Utilities for reproducibility, device selection, logging, and label formats."""

from __future__ import annotations

import random
from datetime import datetime
from typing import Dict, List

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Using device: {device}")
    return device


def log(message: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {message}")


# Map FiNER-ORD underscore BIO tags to seqeval / standard IOB2 strings
UNDERSCORE_TO_SEQEVAL: Dict[str, str] = {
    "O": "O",
    "PER_B": "B-PER",
    "PER_I": "I-PER",
    "LOC_B": "B-LOC",
    "LOC_I": "I-LOC",
    "ORG_B": "B-ORG",
    "ORG_I": "I-ORG",
}


def tag_to_seqeval(label_name: str) -> str:
    return UNDERSCORE_TO_SEQEVAL[label_name]


def sequences_for_seqeval(
    labels: torch.Tensor,
    predictions: torch.Tensor,
    id2label: Dict[int, str],
) -> tuple[List[List[str]], List[List[str]]]:
    """Build seqeval label sequences (mask -100; IOB2 strings per sentence)."""
    lab = labels.detach().cpu().numpy()
    pred = predictions.detach().cpu().numpy()
    y_true: List[List[str]] = []
    y_pred: List[List[str]] = []
    for lab_row, pred_row in zip(lab, pred):
        t_seq: List[str] = []
        p_seq: List[str] = []
        for l, p in zip(lab_row, pred_row):
            if l == -100:
                continue
            t_seq.append(tag_to_seqeval(id2label[int(l)]))
            p_seq.append(tag_to_seqeval(id2label[int(p)]))
        if t_seq:
            y_true.append(t_seq)
            y_pred.append(p_seq)
    return y_true, y_pred

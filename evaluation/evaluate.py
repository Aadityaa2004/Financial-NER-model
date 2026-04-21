"""Test-set evaluation: seqeval entity report + token-level accuracy."""

from __future__ import annotations

import os

import torch
from seqeval.metrics import classification_report
from seqeval.scheme import IOB2
from sklearn.metrics import accuracy_score
from transformers import AutoModelForTokenClassification

from config import Config
from utils.helpers import log, sequences_for_seqeval


def run_test_evaluation(
    model: AutoModelForTokenClassification,
    test_loader: torch.utils.data.DataLoader,
    config: Config,
    device: torch.device,
) -> tuple[str, float]:
    model.eval()
    all_true_seq: list[list[str]] = []
    all_pred_seq: list[list[str]] = []
    true_tokens: list[int] = []
    pred_tokens: list[int] = []

    with torch.no_grad():
        for batch in test_loader:
            labels = batch["labels"].to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            preds = outputs.logits.argmax(dim=-1)

            yt, yp = sequences_for_seqeval(labels.cpu(), preds.cpu(), config.id2label)
            all_true_seq.extend(yt)
            all_pred_seq.extend(yp)

            lab = labels.detach().cpu().numpy()
            pr = preds.detach().cpu().numpy()
            for lab_row, pred_row in zip(lab, pr):
                for l, p in zip(lab_row, pred_row):
                    if l == -100:
                        continue
                    true_tokens.append(int(l))
                    pred_tokens.append(int(p))

    report_str = classification_report(
        all_true_seq,
        all_pred_seq,
        scheme=IOB2,
        mode="strict",
    )
    tok_acc = float(accuracy_score(true_tokens, pred_tokens))

    log("Test — token-level accuracy (first subword positions): {:.4f}".format(tok_acc))
    log("seqeval classification_report (strict IOB2):\n" + report_str)

    os.makedirs(config.results_dir, exist_ok=True)
    out_path = os.path.join(
        config.results_dir, f"{config.experiment_name}_classification_report.txt"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("Token-level accuracy (masked): {:.4f}\n\n".format(tok_acc))
        f.write(report_str)
        f.write("\n")
    log(f"Wrote report to {out_path}")

    return report_str, tok_acc


def load_best_model(config: Config, device: torch.device) -> AutoModelForTokenClassification:
    model = AutoModelForTokenClassification.from_pretrained(config.checkpoint_dir)
    return model.to(device)

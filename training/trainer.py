"""Manual training loop with validation F1 (seqeval), early stopping, and checkpointing."""

from __future__ import annotations

import time

import torch
from seqeval.metrics import f1_score
from torch.optim import AdamW
from tqdm import tqdm
from transformers import PreTrainedTokenizerBase, get_linear_schedule_with_warmup

from config import Config
from utils.helpers import log, sequences_for_seqeval


def _validate_epoch(
    model: torch.nn.Module,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    id2label: dict,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_true: list[list[str]] = []
    all_pred: list[list[str]] = []
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            total_loss += float(loss.item())
            n_batches += 1
            preds = outputs.logits.argmax(dim=-1)
            yt, yp = sequences_for_seqeval(batch["labels"], preds, id2label)
            all_true.extend(yt)
            all_pred.extend(yp)
    avg_loss = total_loss / max(n_batches, 1)
    f1 = f1_score(all_true, all_pred)
    return avg_loss, f1


def train(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    config: Config,
    device: torch.device,
    tokenizer: PreTrainedTokenizerBase,
) -> tuple[int, float, float]:
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    num_training_steps = len(train_loader) * config.num_epochs
    num_warmup_steps = int(config.warmup_ratio * num_training_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )

    best_f1: float = -1.0
    best_epoch = 0
    patience_used = 0
    t0 = time.perf_counter()

    for epoch in range(config.num_epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.num_epochs}", leave=False)
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            if config.clip_grad_max_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=config.clip_grad_max_norm
                )
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_train_loss = running_loss / max(len(train_loader), 1)
        val_loss, val_f1 = _validate_epoch(model, val_loader, device, config.id2label)
        log(
            f"Epoch {epoch + 1}/{config.num_epochs} — "
            f"train_loss={avg_train_loss:.4f} val_loss={val_loss:.4f} val_entity_f1={val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch + 1
            patience_used = 0
            model.save_pretrained(config.checkpoint_dir)
            tokenizer.save_pretrained(config.checkpoint_dir)
            log(f"  New best validation entity F1={best_f1:.4f}; checkpoint saved to {config.checkpoint_dir}")
        else:
            patience_used += 1
            if patience_used >= config.early_stopping_patience:
                log(
                    f"Early stopping: no improvement in entity F1 for {config.early_stopping_patience} epochs."
                )
                break

    elapsed = time.perf_counter() - t0
    log(
        f"Training summary — best_epoch={best_epoch} best_val_entity_f1={best_f1:.4f} "
        f"total_time_s={elapsed:.1f}"
    )
    return best_epoch, best_f1, elapsed

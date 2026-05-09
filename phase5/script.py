import os
import random
import json
import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    get_linear_schedule_with_warmup,
)
from datasets import load_dataset
from seqeval.metrics import classification_report as seq_classification_report
from seqeval.metrics import f1_score as seq_f1_score
from sklearn.metrics import accuracy_score
from tqdm import tqdm

# ─────────────────────────── Config ────────────────────────────────────────

MODEL_NAME    = "roberta-large"          # backbone (Shah et al. 2023 candidate)
DATASET_NAME  = "gtfintechlab/finer-ord"
LEARNING_RATE = 1e-5                     # from Shah et al. [2023]
BATCH_SIZE    = 8                        # from Shah et al. [2023]
MAX_EPOCHS    = 20
PATIENCE      = 3                        # early stopping on val entity F1
WARMUP_RATIO  = 0.1
WEIGHT_DECAY  = 0.01
GRAD_CLIP     = 1.0
MAX_LEN       = 128
SEED          = 42
OUTPUT_DIR    = "outputs_phase5"

LABEL_LIST = ["O", "PER_B", "PER_I", "LOC_B", "LOC_I", "ORG_B", "ORG_I"]
LABEL2ID   = {l: i for i, l in enumerate(LABEL_LIST)}
ID2LABEL   = {i: l for i, l in enumerate(LABEL_LIST)}
NUM_LABELS = len(LABEL_LIST)

# seqeval expects B-TYPE / I-TYPE format
def label_to_seqeval(label: str) -> str:
    if label == "O":
        return "O"
    entity, bio = label.rsplit("_", 1)   # PER_B → ("PER", "B")
    return f"{bio}-{entity}"             # → "B-PER"

# ─────────────────────────── Utilities ─────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

# ─────────────────────────── Dataset ───────────────────────────────────────

class FiNERDataset(Dataset):
    """
    Loads one split of FiNER-ORD and tokenises with RoBERTa tokenizer.
    Label alignment: first subword = real label; other subwords / specials = -100.
    """

    def __init__(self, hf_split, tokenizer, max_len: int):
        self.examples = []

        # Group rows by (doc_idx, sent_idx); preserve order via enumerate (Hub schema:
        # gold_token, gold_label — no per-row "index"; see data/load_data.py).
        sentences: dict = {}
        for row_idx, row in enumerate(hf_split):
            key = (int(row["doc_idx"]), int(row["sent_idx"]))
            sentences.setdefault(key, []).append((row_idx, row))

        for key in sorted(sentences):
            items = sorted(sentences[key], key=lambda x: x[0])
            tokens = [str(r["gold_token"]) for _, r in items]
            labels = [ID2LABEL[int(r["gold_label"])] for _, r in items]

            encoding = tokenizer(
                tokens,
                is_split_into_words=True,
                truncation=True,
                padding="max_length",
                max_length=max_len,
                return_tensors="pt",
            )

            word_ids = encoding.word_ids(batch_index=0)
            label_ids = []
            prev_word = None
            for wid in word_ids:
                if wid is None:
                    label_ids.append(-100)
                elif wid != prev_word:
                    label_ids.append(LABEL2ID[labels[wid]])
                else:
                    label_ids.append(-100)
                prev_word = wid

            self.examples.append({
                "input_ids":      encoding["input_ids"].squeeze(0),
                "attention_mask": encoding["attention_mask"].squeeze(0),
                "labels":         torch.tensor(label_ids, dtype=torch.long),
                "word_ids":       word_ids,
                "raw_labels":     labels,
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        return {
            "input_ids":      ex["input_ids"],
            "attention_mask": ex["attention_mask"],
            "labels":         ex["labels"],
        }

    def get_raw(self, idx):
        return self.examples[idx]

# ─────────────────────────── Training ──────────────────────────────────────

def train_one_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="  train", leave=False):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    return total_loss / len(loader)

# ─────────────────────────── Evaluation ────────────────────────────────────

def evaluate(model, dataset_obj, loader, device):
    """
    Returns (entity_macro_f1, token_accuracy, seqeval_report_str, per_class_f1).
    """
    model.eval()
    all_true_seqeval = []
    all_pred_seqeval = []
    all_true_tok     = []
    all_pred_tok     = []

    with torch.no_grad():
        for i, batch in enumerate(loader):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = outputs.logits
            preds  = torch.argmax(logits, dim=-1).cpu().numpy()
            lbls   = labels.cpu().numpy()

            for j in range(preds.shape[0]):
                true_seq, pred_seq = [], []
                global_idx = i * loader.batch_size + j
                if global_idx >= len(dataset_obj):
                    continue

                for pos, (p, l) in enumerate(zip(preds[j], lbls[j])):
                    if l == -100:
                        continue
                    all_true_tok.append(l)
                    all_pred_tok.append(p)
                    true_seq.append(label_to_seqeval(ID2LABEL[l]))
                    pred_seq.append(label_to_seqeval(ID2LABEL[p]))

                if true_seq:
                    all_true_seqeval.append(true_seq)
                    all_pred_seqeval.append(pred_seq)

    macro_f1   = seq_f1_score(all_true_seqeval, all_pred_seqeval, average="macro", mode="strict")
    report_str = seq_classification_report(
        all_true_seqeval, all_pred_seqeval, mode="strict", scheme=None
    )
    tok_acc = accuracy_score(all_true_tok, all_pred_tok)

    # Per-class F1
    report_dict = seq_classification_report(
        all_true_seqeval, all_pred_seqeval, mode="strict",
        scheme=None, output_dict=True
    )
    per_class = {
        "LOC": report_dict.get("LOC", {}).get("f1-score", 0.0),
        "ORG": report_dict.get("ORG", {}).get("f1-score", 0.0),
        "PER": report_dict.get("PER", {}).get("f1-score", 0.0),
    }
    return macro_f1, tok_acc, report_str, per_class

# ─────────────────────────── Main ──────────────────────────────────────────

def main():
    set_seed(SEED)
    device = get_device()
    print(f"Using device: {device}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "checkpoints"), exist_ok=True)

    # ── Load data ────────────────────────────────────────────────────────
    print("Loading FiNER-ORD dataset …")
    raw = load_dataset(DATASET_NAME)
    train_split = raw["train"]
    val_split   = raw["validation"]
    test_split  = raw["test"]

    # ── Tokenizer & model ─────────────────────────────────────────────────
    print(f"Loading tokenizer and model: {MODEL_NAME} …")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, add_prefix_space=True)
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    model.to(device)

    # ── Build datasets ────────────────────────────────────────────────────
    print("Building datasets …")
    train_ds = FiNERDataset(train_split, tokenizer, MAX_LEN)
    val_ds   = FiNERDataset(val_split,   tokenizer, MAX_LEN)
    test_ds  = FiNERDataset(test_split,  tokenizer, MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

    # ── Optimizer & scheduler ─────────────────────────────────────────────
    total_steps  = len(train_loader) * MAX_EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # ── Training loop ─────────────────────────────────────────────────────
    best_val_f1    = 0.0
    patience_count = 0
    history        = []

    print("\nStarting training …")
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device)
        val_f1, val_acc, _, val_per_class = evaluate(model, val_ds, val_loader, device)

        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | "
            f"val_entity_F1={val_f1:.4f} | val_tok_acc={val_acc:.4f}"
        )
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_f1": val_f1,
            "val_acc": val_acc,
        })

        if val_f1 > best_val_f1:
            best_val_f1    = val_f1
            patience_count = 0
            ckpt_path = os.path.join(OUTPUT_DIR, "checkpoints", "best_model")
            model.save_pretrained(ckpt_path)
            tokenizer.save_pretrained(ckpt_path)
            print(f"  ✓ New best val F1={val_f1:.4f}. Checkpoint saved.")
        else:
            patience_count += 1
            print(f"  No improvement ({patience_count}/{PATIENCE})")
            if patience_count >= PATIENCE:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    # ── Test evaluation ───────────────────────────────────────────────────
    print("\nLoading best checkpoint for test evaluation …")
    ckpt_path = os.path.join(OUTPUT_DIR, "checkpoints", "best_model")
    model = AutoModelForTokenClassification.from_pretrained(ckpt_path)
    model.to(device)

    test_f1, test_acc, report_str, test_per_class = evaluate(
        model, test_ds, test_loader, device
    )

    print("\n" + "=" * 60)
    print("TEST RESULTS — seqeval strict IOB2 entity-level F1")
    print("=" * 60)
    print(report_str)
    print(f"Token-level accuracy (first subword): {test_acc:.4f}")
    print(f"Macro entity F1: {test_f1:.4f}")
    print(f"LOC F1: {test_per_class['LOC']:.4f}")
    print(f"ORG F1: {test_per_class['ORG']:.4f}")
    print(f"PER F1: {test_per_class['PER']:.4f}")

    # ── Save results ──────────────────────────────────────────────────────
    results = {
        "model":         MODEL_NAME,
        "test_macro_f1": test_f1,
        "test_tok_acc":  test_acc,
        "per_class_f1":  test_per_class,
        "best_val_f1":   best_val_f1,
        "history":       history,
    }
    out_path = os.path.join(OUTPUT_DIR, "results_roberta_large.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    report_path = os.path.join(OUTPUT_DIR, "classification_report_roberta_large.txt")
    with open(report_path, "w") as f:
        f.write(f"Model: {MODEL_NAME}\n")
        f.write(f"Token-level accuracy (masked): {test_acc:.4f}\n\n")
        f.write(report_str)
        f.write(f"\nMacro entity F1 : {test_f1:.4f}\n")
        f.write(f"LOC F1           : {test_per_class['LOC']:.4f}\n")
        f.write(f"ORG F1           : {test_per_class['ORG']:.4f}\n")
        f.write(f"PER F1           : {test_per_class['PER']:.4f}\n")

    print(f"\nResults saved to {out_path}")
    print(f"Report saved to  {report_path}")


if __name__ == "__main__":
    main()
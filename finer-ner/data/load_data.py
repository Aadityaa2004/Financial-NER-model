"""Load FiNER-ORD, reconstruct sentences, tokenize with subword label alignment."""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Dict, List, Tuple

import torch
from datasets import Dataset, DatasetDict, load_dataset
from torch.utils.data import DataLoader, Dataset as TorchDataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from config import Config
from utils.helpers import log


def _resolve_split(raw: DatasetDict, preferred: str, fallbacks: List[str]) -> Dataset:
    keys = list(raw.keys())
    for name in [preferred] + fallbacks:
        if name in raw:
            return raw[name]
    raise KeyError(f"None of {preferred!r} / {fallbacks} in dataset splits: {keys}")


def _group_sentences(token_rows: Dataset) -> List[Tuple[List[str], List[int]]]:
    """Group flat token rows by (doc_idx, sent_idx); preserve row order within each sentence."""
    groups: Dict[tuple, List[tuple]] = defaultdict(list)
    for row_idx, row in enumerate(token_rows):
        key = (int(row["doc_idx"]), int(row["sent_idx"]))
        groups[key].append((row_idx, str(row["gold_token"]), int(row["gold_label"])))

    sentences: List[Tuple[List[str], List[int]]] = []
    for key in sorted(groups.keys()):
        items = sorted(groups[key], key=lambda x: x[0])
        tokens = [t for _, t, _ in items]
        labels = [lab for _, _, lab in items]
        sentences.append((tokens, labels))
    return sentences


def _tokenize_sentence(
    tokens: List[str],
    labels: List[int],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
) -> Dict[str, List[int]]:
    encoded = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors=None,
    )
    word_ids = encoded.word_ids(batch_index=0)
    label_ids: List[int] = []
    previous_word_idx: int | None = None
    for word_idx in word_ids:
        if word_idx is None:
            label_ids.append(-100)
        elif word_idx != previous_word_idx:
            label_ids.append(labels[word_idx])
        else:
            label_ids.append(-100)
        previous_word_idx = word_idx
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "labels": label_ids,
    }


class NerDataset(TorchDataset):
    def __init__(self, encodings: Dict[str, List[List[int]]]):
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = encodings["labels"]

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def _print_data_sanity(
    first_tokens: List[str],
    first_labels: List[int],
    sample_enc: Dict[str, List[int]],
    tokenizer: PreTrainedTokenizerBase,
    id2label: Dict[int, str],
) -> None:
    log("Data sanity — first reconstructed sentence:")
    log(f"  tokens ({len(first_tokens)}): {first_tokens[:20]}{'...' if len(first_tokens) > 20 else ''}")
    log(
        "  labels: "
        + str([id2label[l] for l in first_labels[:20]])
        + ("..." if len(first_labels) > 20 else "")
    )
    log(f"  input_ids shape (list len): {len(sample_enc['input_ids'])}")
    log(f"  input_ids (first 24): {sample_enc['input_ids'][:24]}")
    log(f"  aligned labels (first 24): {sample_enc['labels'][:24]}")
    log(f"  decoded (no special skip): {tokenizer.decode(sample_enc['input_ids'][:24])}")


def load_and_prepare(config: Config) -> Tuple[DataLoader, DataLoader, DataLoader, PreTrainedTokenizerBase]:
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.results_dir, exist_ok=True)

    raw = load_dataset(config.dataset_name)
    train_hf = _resolve_split(raw, "train", [])
    val_hf = _resolve_split(raw, "validation", ["val", "dev", "valid"])
    test_hf = _resolve_split(raw, "test", [])

    log(
        f"Dataset rows — train: {len(train_hf)}, val: {len(val_hf)}, test: {len(test_hf)}"
    )

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    train_sents = _group_sentences(train_hf)
    val_sents = _group_sentences(val_hf)
    test_sents = _group_sentences(test_hf)

    log(f"Sentences — train: {len(train_sents)}, val: {len(val_sents)}, test: {len(test_sents)}")

    def build_encodings(sentences: List[Tuple[List[str], List[int]]]) -> Dict[str, List[List[int]]]:
        batch: Dict[str, List[List[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
        for tokens, labels in sentences:
            enc = _tokenize_sentence(tokens, labels, tokenizer, config.max_length)
            batch["input_ids"].append(enc["input_ids"])
            batch["attention_mask"].append(enc["attention_mask"])
            batch["labels"].append(enc["labels"])
        return batch

    train_enc = build_encodings(train_sents)
    val_enc = build_encodings(val_sents)
    test_enc = build_encodings(test_sents)

    if train_sents:
        t0, l0 = train_sents[0]
        enc0 = _tokenize_sentence(t0, l0, tokenizer, config.max_length)
        _print_data_sanity(t0, l0, enc0, tokenizer, config.id2label)

    train_loader = DataLoader(
        NerDataset(train_enc),
        batch_size=config.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(NerDataset(val_enc), batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(NerDataset(test_enc), batch_size=config.batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, tokenizer

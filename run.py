"""Entrypoint: data → train → test evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config
from data.load_data import load_and_prepare
from evaluation.evaluate import load_best_model, run_test_evaluation
from model.ner_model import get_model
from training.trainer import train
from utils.helpers import get_device, log, set_seed


def main() -> None:
    config = Config()
    set_seed(config.seed)
    device = get_device()

    train_loader, val_loader, test_loader, tokenizer = load_and_prepare(config)
    model = get_model(config, device)

    train(model, train_loader, val_loader, config, device, tokenizer)

    log("Loading best checkpoint for test evaluation...")
    best_model = load_best_model(config, device)
    run_test_evaluation(best_model, test_loader, config, device)


if __name__ == "__main__":
    main()

"""Entrypoint: data → train → test evaluation."""

from __future__ import annotations

import argparse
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

EXPERIMENT_CHOICES = (
    "baseline",
    "no_warmup",
    "no_weight_decay",
    "no_grad_clip",
    "no_early_stopping",
    "roberta",
    "high_dropout",
    "low_lr",
)


def config_for_experiment(experiment: str) -> Config:
    """Build training/eval config for the named ablation; paths use experiment_name."""
    checkpoint_dir = f"outputs/checkpoints/{experiment}/"
    config = Config(
        experiment_name=experiment,
        checkpoint_dir=checkpoint_dir,
    )

    if experiment == "no_warmup":
        config.warmup_ratio = 0.0
    elif experiment == "no_weight_decay":
        config.weight_decay = 0.0
    elif experiment == "no_grad_clip":
        config.clip_grad_max_norm = None
    elif experiment == "no_early_stopping":
        config.early_stopping_patience = config.num_epochs
    elif experiment == "roberta":
        config.model_name = "roberta-base"
    elif experiment == "high_dropout":
        config.hidden_dropout_prob = 0.3
    elif experiment == "low_lr":
        config.learning_rate = 2e-5
    # baseline: defaults only

    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="FiNER-ORD NER training / ablations")
    parser.add_argument(
        "--experiment",
        choices=EXPERIMENT_CHOICES,
        default="baseline",
        help="Ablation preset (default: baseline).",
    )
    args = parser.parse_args()

    config = config_for_experiment(args.experiment)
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

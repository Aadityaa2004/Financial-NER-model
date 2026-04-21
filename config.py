"""Central configuration for the FiNER-ORD NER pipeline."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Config:
    experiment_name: str = "baseline"
    model_name: str = "bert-base-uncased"
    dataset_name: str = "gtfintechlab/finer-ord"
    max_length: int = 128
    batch_size: int = 32
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    num_epochs: int = 10
    warmup_ratio: float = 0.1
    early_stopping_patience: int = 3
    clip_grad_max_norm: Optional[float] = 1.0
    hidden_dropout_prob: Optional[float] = None
    seed: int = 42
    output_dir: str = "outputs/"
    checkpoint_dir: str = "outputs/checkpoints/"
    results_dir: str = "outputs/results/"
    label_list: List[str] = field(
        default_factory=lambda: [
            "O",
            "PER_B",
            "PER_I",
            "LOC_B",
            "LOC_I",
            "ORG_B",
            "ORG_I",
        ]
    )
    id2label: Dict[int, str] = field(init=False)
    label2id: Dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        self.id2label = {i: lab for i, lab in enumerate(self.label_list)}
        self.label2id = {lab: i for i, lab in enumerate(self.label_list)}

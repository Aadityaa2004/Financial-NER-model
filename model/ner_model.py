"""Token classification model wrapper."""

import torch
from transformers import AutoModelForTokenClassification

from config import Config


def get_model(config: Config, device: torch.device) -> AutoModelForTokenClassification:
    model = AutoModelForTokenClassification.from_pretrained(
        config.model_name,
        num_labels=len(config.label_list),
        id2label=config.id2label,
        label2id=config.label2id,
    )
    return model.to(device)

"""Token classification model wrapper."""

import torch
from transformers import AutoConfig, AutoModelForTokenClassification

from config import Config


def get_model(config: Config, device: torch.device) -> AutoModelForTokenClassification:
    if config.hidden_dropout_prob is not None:
        model_config = AutoConfig.from_pretrained(config.model_name)
        model_config.num_labels = len(config.label_list)
        model_config.id2label = config.id2label
        model_config.label2id = config.label2id
        model_config.hidden_dropout_prob = config.hidden_dropout_prob
        model = AutoModelForTokenClassification.from_pretrained(
            config.model_name,
            config=model_config,
        )
    else:
        model = AutoModelForTokenClassification.from_pretrained(
            config.model_name,
            num_labels=len(config.label_list),
            id2label=config.id2label,
            label2id=config.label2id,
        )
    return model.to(device)

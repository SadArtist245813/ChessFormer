"""Adapt DINOv2 with LoRA. Original backbone matrices stay frozen."""
from ..engine import TrainConfig, seed_all, train_model
from .model import Generalist, ModelConfig


MODEL = ModelConfig(rank=8, alpha=16, dropout=.05)


def train(config=None, model_config=None):
    config = config or TrainConfig(lr=1e-4)
    seed_all(config.seed)
    model = Generalist(model_config or MODEL)
    return train_model(model, 'generalist', config)

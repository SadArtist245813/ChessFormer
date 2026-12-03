"""Train the specialist. Settings are deliberately kept easy to edit."""
from ..engine import TrainConfig, seed_all, train_model
from .model import ModelConfig, Specialist


# -- model settings --
MODEL = ModelConfig(width=128, layers=4, heads=4, dropout=.1, templates=8)


def train(config=None, model_config=None):
    config = config or TrainConfig()
    seed_all(config.seed)
    model = Specialist(model_config or MODEL)
    return train_model(model, 'specialist', config)

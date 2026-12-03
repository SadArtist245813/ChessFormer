"""Validation-only controlled experiments. These never access the test split."""
from dataclasses import replace
import json
from pathlib import Path

from .engine import TrainConfig
from .specialist.model import ModelConfig
from .specialist.train import train


def run(data='vision_data', output='vision_runs/ablations', device='cpu', epochs=3):
    baseline = TrainConfig(data=data, output=output, epochs=epochs, device=device)
    variants = [
        ('control', baseline, ModelConfig()),
        ('no_appearance_augmentation', replace(baseline, augment=False), ModelConfig()),
        ('no_regularization', replace(baseline, weight_decay=0, smoothing=0), ModelConfig(dropout=0, drop_path=0)),
        ('constant_lr', replace(baseline, schedule=False), ModelConfig()),
        ('no_dynamic_geometry', baseline, ModelConfig(geometry=False)),
    ]
    rows = []
    for name, config, model_config in variants:
        summary = train(replace(config, output=str(Path(output) / name)), model_config)
        rows.append({'variant': name, 'best_validation_loss': summary['best_validation']['loss'],
                     'best_validation_accuracy': summary['best_validation']['accuracy'],
                     'completed_epochs': summary['completed_epochs'], 'wall_seconds': summary['wall_seconds']})
    Path(output, 'ablation_results.json').write_text(json.dumps(rows, indent=2))
    return rows

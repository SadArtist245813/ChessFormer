"""A general-purpose vision foundation model adapted to next-move prediction."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..actions import META_DIM
from ..heads import MoveHead


@dataclass
class ModelConfig:
    pretrained_id: str = 'facebook/dinov2-small'
    revision: str = 'ed25f3a31f01632728cabb09d1542f84ab7b0056'
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.05


class LoRALinear(nn.Module):
    """W(x) + alpha/r * B(A(x)); W frozen, A random, B initially zero."""
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.A = nn.Linear(base.in_features, rank, bias=False)
        self.B = nn.Linear(rank, base.out_features, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / rank
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + self.B(self.A(self.dropout(x))) * self.scale


class Generalist(nn.Module):
    def __init__(self, config=None, backbone=None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        if backbone is None:
            from transformers import Dinov2Model
            backbone = Dinov2Model.from_pretrained(c.pretrained_id, revision=c.revision,
                                                   use_safetensors=True)
        self.backbone = backbone
        self.backbone.requires_grad_(False)
        replacements = []
        for name, module in self.backbone.named_modules():
            if isinstance(module, nn.Linear) and name.split('.')[-1] in ('query', 'value'):
                replacements.append((name, module))
        if not replacements:
            raise RuntimeError('No DINOv2 query/value projections found. Check transformers version.')
        for name, module in replacements:
            parent_name, leaf = name.rsplit('.', 1)
            parent = self.backbone.get_submodule(parent_name)
            setattr(parent, leaf, LoRALinear(module, c.rank, c.alpha, c.dropout))
        self.adapter_modules = [name for name, _ in replacements]
        width = self.backbone.config.hidden_size
        self.state_embedding = nn.Sequential(nn.Linear(META_DIM, width), nn.GELU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)
        self.head = MoveHead(width)

    def forward(self, image, meta):
        # At 112px / patch14, DINOv2 emits exactly 64 patch tokens + CLS.
        x = self.backbone(pixel_values=image).last_hidden_state[:, 1:]
        if x.shape[1] != 64:
            raise ValueError('Expected 112x112 images and a patch14 DINOv2 backbone.')
        x = x + self.state_embedding(meta).unsqueeze(1)
        return self.head(self.norm(x))

    def loss(self, prediction, target, smoothing=0.05):
        return F.cross_entropy(prediction, target, label_smoothing=smoothing)

    @torch.no_grad()
    def predict(self, image, meta):
        return self(image, meta)

    def adapter_state(self):
        trainable = {name for name, p in self.named_parameters() if p.requires_grad}
        return {name: value.detach().cpu() for name, value in self.state_dict().items() if name in trainable}

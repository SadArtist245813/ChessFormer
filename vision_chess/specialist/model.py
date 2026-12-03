"""Square-aligned visual transformer; no piece/state reconstruction as a shortcut."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..actions import META_DIM
from ..heads import MoveHead
from ..render import IMAGE_SIZE


# -- settings --
@dataclass
class ModelConfig:
    width: int = 128
    layers: int = 4
    heads: int = 4
    dropout: float = 0.1
    templates: int = 8
    drop_path: float = 0.05
    geometry: bool = True


class DropPath(nn.Module):
    def __init__(self, probability):
        super().__init__()
        self.probability = probability

    def forward(self, x):
        if not self.training or self.probability == 0:
            return x
        keep = 1 - self.probability
        mask = x.new_empty((x.shape[0], 1, 1)).bernoulli_(keep)
        return x * mask / keep


class GeometryAttention(nn.Module):
    """Dynamic mixing of shared 64x64 bias templates (GAB-inspired, not exact)."""
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.qkv = nn.Linear(config.width, config.width * 3)
        self.output = nn.Linear(config.width, config.width)
        self.mix = nn.Sequential(nn.Linear(config.width, config.width), nn.GELU(),
                                 nn.Linear(config.width, config.heads * config.templates))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, templates):
        batch, tokens, width = x.shape
        q, k, v = self.qkv(x).reshape(batch, tokens, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        mixture = self.mix(x.mean(1)).reshape(batch, self.heads, -1)
        bias = torch.einsum('bht,tij->bhij', mixture, templates)
        # Explicit attention keeps this model portable across PyTorch versions.
        weights = (q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1]) + bias).softmax(-1)
        x = (self.dropout(weights) @ v).transpose(1, 2).reshape(batch, tokens, width)
        return self.output(x)


class TransformerBlock(nn.Module):
    def __init__(self, config, drop_path):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.width)
        self.attention = GeometryAttention(config)
        self.norm2 = nn.LayerNorm(config.width)
        self.mlp = nn.Sequential(nn.Linear(config.width, config.width * 4), nn.GELU(),
                                 nn.Dropout(config.dropout), nn.Linear(config.width * 4, config.width),
                                 nn.Dropout(config.dropout))
        self.drop_path = DropPath(drop_path)

    def forward(self, x, templates):
        x = x + self.drop_path(self.attention(self.norm1(x), templates))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class Specialist(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        patch = IMAGE_SIZE // 8
        # Conv only performs a shared linear projection of each square's pixels.
        self.patch_embedding = nn.Conv2d(3, c.width, patch, stride=patch)
        self.row_embedding = nn.Parameter(torch.randn(1, 8, 1, c.width) * .02)
        self.column_embedding = nn.Parameter(torch.randn(1, 1, 8, c.width) * .02)
        self.state_embedding = nn.Sequential(nn.Linear(META_DIM, c.width), nn.GELU(), nn.Linear(c.width, c.width))
        self.templates = nn.Parameter(torch.randn(c.templates, 64, 64) * .01, requires_grad=c.geometry)
        if not c.geometry:
            nn.init.zeros_(self.templates)
        self.blocks = nn.ModuleList([TransformerBlock(c, c.drop_path * (i + 1) / c.layers) for i in range(c.layers)])
        self.norm = nn.LayerNorm(c.width)
        self.head = MoveHead(c.width)

    def forward(self, image, meta):
        x = self.patch_embedding(image).flatten(2).transpose(1, 2)  # (B, 64, D)
        position = (self.row_embedding + self.column_embedding).reshape(1, 64, -1)
        x = x + position + self.state_embedding(meta).unsqueeze(1)
        for block in self.blocks:
            x = block(x, self.templates)
        return self.head(self.norm(x))  # (B, 1968)

    def loss(self, prediction, target, smoothing=0.05):
        return F.cross_entropy(prediction, target, label_smoothing=smoothing)

    @torch.no_grad()
    def predict(self, image, meta):
        return self(image, meta)

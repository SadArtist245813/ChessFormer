"""A shared from-to policy head, inspired by Chessformer's action structure."""
import math
import chess
import torch
from torch import nn

from .actions import ACTIONS, square_to_token


class MoveHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.promotion = nn.Linear(width, 4)
        self.bias = nn.Parameter(torch.zeros(len(ACTIONS)))
        source, target, promo = [], [], []
        for uci in ACTIONS:
            move = chess.Move.from_uci(uci)
            source.append(square_to_token(move.from_square))
            target.append(square_to_token(move.to_square))
            promo.append('qrbn'.index(uci[4]) if len(uci) == 5 else 0)
        self.register_buffer('sources', torch.tensor(source), persistent=False)
        self.register_buffer('targets', torch.tensor(target), persistent=False)
        self.register_buffer('promotions', torch.tensor(promo), persistent=False)
        self.register_buffer('is_promotion', torch.tensor([len(m) == 5 for m in ACTIONS]), persistent=False)

    def forward(self, squares):
        # squares: (B, 64, D), row-major a8..h1.
        scores = self.query(squares) @ self.key(squares).transpose(-2, -1)
        scores = scores / math.sqrt(squares.shape[-1])  # (B, 64, 64)
        logits = scores[:, self.sources, self.targets]
        promotion = self.promotion(squares)[:, self.targets, self.promotions]
        return logits + promotion * self.is_promotion + self.bias

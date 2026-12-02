"""Recommend a move from a rendered board or a clean board screenshot.

FEN supplies turn/rights/EP and the common legality filter. Piece placement is
not passed into either model, but is required by the external rules filter.
"""
from pathlib import Path
import chess
from PIL import Image
import torch

from .actions import ACTIONS, legal_ids, metadata
from .engine import load_weights
from .render import IMAGE_SIZE, image_tensor, render_board


def predict(checkpoint, fen, image_path=None, device='cpu'):
    board = chess.Board(fen)
    ids = legal_ids(board)
    if not ids:
        return []
    image = Image.open(image_path).convert('RGB').resize((IMAGE_SIZE, IMAGE_SIZE)) if image_path else render_board(board)
    model, _ = load_weights(checkpoint, device)
    with torch.no_grad():
        logits = model(image_tensor(image).unsqueeze(0).to(device), metadata(board).unsqueeze(0).to(device))[0]
        mask = torch.zeros(len(ACTIONS), device=device, dtype=torch.bool)
        mask[ids] = True
        probabilities = logits.masked_fill(~mask, -1e9).softmax(-1)
        values, indices = probabilities.topk(min(5, len(ids)))
    return [{'move': ACTIONS[i], 'probability': p} for i, p in zip(indices.tolist(), values.tolist())]

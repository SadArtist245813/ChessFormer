"""A small causal chess transformer trained on data/dataset.parquet.

Dependencies: torch, pyarrow, python-chess.
Train: python train.py (edit the settings at the top of train.py)
Move:  python model.py --moves e2e4 e7e5 g1f3
Training imitates recorded moves; it does not perform search or self-play.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import chess
import torch
import torch.nn as nn
import torch.nn.functional as F


# -- move vocabulary --
# Fixed vocabulary includes every source/destination pair and all promotions.
# PAD is ignored by the loss; BOS marks the standard initial position.
MOVES = [a + b for a in chess.SQUARE_NAMES for b in chess.SQUARE_NAMES if a != b]
MOVES += [a + b + p for a in chess.SQUARE_NAMES for b in chess.SQUARE_NAMES
          if a[1] + b[1] in ('78', '21')
          and abs(ord(a[0]) - ord(b[0])) <= 1 for p in 'qrbn']
TOKENS = ['<pad>', '<bos>'] + MOVES
MOVE_TO_ID = {move: i for i, move in enumerate(TOKENS)}
PAD, BOS = 0, 1


# -- model settings --
@dataclass
class ModelConfig:
    context_length: int = 256
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 4
    dropout: float = 0.1


# -- chess transformer --
class ChessTransformer(nn.Module):
    """Predict next UCI move from previous moves, starting at the initial board."""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        self.token_embedding = nn.Embedding(len(TOKENS), c.d_model, padding_idx=PAD)
        self.position_embedding = nn.Embedding(c.context_length, c.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=c.d_model, nhead=c.nhead, dim_feedforward=4 * c.d_model,
            dropout=c.dropout, activation='gelu', batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=c.num_layers)
        self.norm = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, len(TOKENS))

    def forward(self, tokens):
        """tokens: long [batch, time]; returns logits [batch, time, vocabulary]."""
        # B = games in the batch, T = moves, C = embedding width.
        length = tokens.size(1)
        if length < 1 or length > self.config.context_length:
            raise ValueError('Sequence length must be between 1 and context_length.')

        positions = torch.arange(length, device=tokens.device)  # (T,)
        x = self.token_embedding(tokens)                       # (B, T, C)
        x = x + self.position_embedding(positions)             # (B, T, C)

        # True blocks attention: a move cannot see future moves or padding.
        causal_mask = torch.ones(length, length, device=tokens.device, dtype=torch.bool).triu(1)
        padding_mask = tokens.eq(PAD)                          # (B, T)
        x = self.transformer(x, mask=causal_mask, src_key_padding_mask=padding_mask)
        x = self.norm(x)                                       # (B, T, C)
        return self.head(x)                                    # (B, T, vocabulary)

    def loss(self, predicted_moves, targets):
        """Next-move cross entropy; padding tokens do not contribute."""
        return F.cross_entropy(
            predicted_moves.reshape(-1, len(TOKENS)),
            targets.reshape(-1),
            ignore_index=PAD,
        )

    @torch.inference_mode()
    def predict(self, tokens):
        """Return move logits with dropout disabled, restoring the previous mode."""
        was_training = self.training
        self.eval()
        try:
            return self(tokens)
        finally:
            self.train(was_training)

    @torch.inference_mode()
    def choose_move(self, board, temperature=0.0):
        """Return a legal chess.Move, or None at game end. Preserve board history."""
        if board.chess960 or board.root().fen() != chess.Board().fen():
            raise ValueError('This model supports standard chess from the initial position only.')
        if board.is_game_over(claim_draw=True):
            return None
        history = [BOS] + [MOVE_TO_ID[m.uci()] for m in board.move_stack]
        if len(history) > self.config.context_length:
            raise ValueError('Game exceeds context_length; train with a larger --context-length.')
        legal = list(board.legal_moves)
        device = next(self.parameters()).device
        tokens = torch.tensor([history], dtype=torch.long, device=device)
        was_training = self.training
        self.eval()
        try:
            logits = self(tokens)[0, -1]
            ids = torch.tensor([MOVE_TO_ID[m.uci()] for m in legal], device=device)
            scores = logits[ids]
            if temperature > 0:
                index = torch.multinomial((scores / temperature).softmax(-1), 1).item()
            else:
                index = scores.argmax().item()
            return legal[index]
        finally:
            self.train(was_training)


# -- checkpoint loading and move command --
def load_model(path, device='cpu'):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint['tokens'] != TOKENS:
        raise ValueError('Checkpoint move vocabulary does not match model.py.')
    model = ChessTransformer(ModelConfig(**checkpoint['config'])).to(device)
    model.load_state_dict(checkpoint['model'])
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description='Choose a legal move with a trained chess transformer.')
    parser.add_argument('--checkpoint', type=Path, default=Path(__file__).resolve().parent / 'chess_model.pt')
    parser.add_argument('--moves', nargs='*', default=[], help='UCI moves from the initial board')
    args = parser.parse_args()
    board = chess.Board()
    for uci in args.moves:
        board.push_uci(uci)
    selected = load_model(args.checkpoint).choose_move(board)
    print(selected.uci() if selected else 'Game over')


if __name__ == '__main__':
    main()

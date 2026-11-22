"""Train the chess transformer: python train.py --max-games 10000 --epochs 5.

Requires torch, python-chess, and pyarrow. Streams moves_uci from Parquet.
Training imitates recorded moves; loss is training loss, not a strength rating.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset

from model import BOS, PAD, TOKENS, MOVE_TO_ID, ChessTransformer, ModelConfig


class ChessGames(IterableDataset):
    """Stream only moves_uci; never load the entire Parquet file into RAM.

    Long games are truncated to preserve absolute move/turn information. No
    windows cross games. Each epoch revisits the first max_games records.
    """

    def __init__(self, path, context_length, max_games):
        super().__init__()
        self.path, self.context_length, self.max_games = path, context_length, max_games

    def __iter__(self):
        parquet = pq.ParquetFile(self.path)
        count = 0
        for batch in parquet.iter_batches(batch_size=256, columns=['moves_uci']):
            for moves in batch.column(0).to_pylist():
                if count >= self.max_games:
                    return
                count += 1
                if not moves:
                    continue
                try:
                    ids = [BOS] + [MOVE_TO_ID[m] for m in moves[:self.context_length]]
                except KeyError as exc:
                    raise ValueError(f'Unknown UCI move in game {count}: {exc}') from exc
                yield torch.tensor(ids[:-1]), torch.tensor(ids[1:])


def collate_games(batch):
    inputs, targets = zip(*batch)
    return (nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=PAD),
            nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=PAD))


def train(args):
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = ModelConfig(context_length=args.context_length)
    model = ChessTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    dataset = ChessGames(args.data, config.context_length, args.max_games)
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate_games)
    print(f'Training on {device}; {sum(p.numel() for p in model.parameters()):,} parameters')
    for epoch in range(args.epochs):
        model.train()
        loss_sum = token_count = 0
        for step, (inputs, targets) in enumerate(loader, 1):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = F.cross_entropy(logits.reshape(-1, len(TOKENS)), targets.reshape(-1),
                                   ignore_index=PAD)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            count = targets.ne(PAD).sum().item()
            loss_sum += loss.item() * count
            token_count += count
            if step % 50 == 0:
                print(f'Epoch {epoch + 1}, batch {step}, loss {loss_sum / token_count:.4f}')
        if not token_count:
            raise ValueError('No training moves were found in the selected games.')
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'config': asdict(config), 'model': model.state_dict(),
                    'tokens': TOKENS, 'epoch': epoch + 1}, args.checkpoint)
        print(f'Epoch {epoch + 1}: loss {loss_sum / token_count:.4f}; saved {args.checkpoint}')


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('Must be a positive integer.')
    return value


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=root / 'data' / 'dataset.parquet')
    parser.add_argument('--checkpoint', type=Path, default=root / 'chess_model.pt')
    parser.add_argument('--epochs', type=positive_int, default=5)
    parser.add_argument('--batch-size', type=positive_int, default=16)
    parser.add_argument('--max-games', type=positive_int, default=10000)
    parser.add_argument('--context-length', type=positive_int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    args = parser.parse_args()
    if not 0 < args.lr < float('inf'):
        parser.error('--lr must be finite and positive')
    if not args.data.is_file():
        parser.error(f'Dataset not found: {args.data}')
    train(args)


if __name__ == '__main__':
    main()

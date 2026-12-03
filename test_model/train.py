"""Train ChessTransformer on data/dataset.parquet.

Run python train.py after editing the settings below. Optional command-line
overrides still work, for example: python train.py --max-games 100 --epochs 1.
Training imitates recorded moves; training loss is not a chess strength rating.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, IterableDataset

from model_test.model import BOS, PAD, TOKENS, MOVE_TO_ID, ChessTransformer, ModelConfig


# -- settings: change these here --
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / 'data' / 'dataset.parquet'
CHECKPOINT_PATH = ROOT / 'chess_model.pt'

BATCH_SIZE = 16          # games per training step
MAX_GAMES = 10000        # first N records revisited each epoch
CONTEXT_LENGTH = 256     # maximum input moves; longer games are truncated
EPOCHS = 5
LR = 3e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
SEED = 42
LOG_EVERY = 50           # batches; checkpoint saved after every epoch


# -- dataset: real chess games, streamed from disk --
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


def make_dataset(args):
    """Each item is (X, y), where y is X shifted forward by one move.

    Example: X = [BOS, e2e4, e7e5], y = [e2e4, e7e5, g1f3].
    The actual values are integer token IDs from model.py.
    """
    return ChessGames(args.data, args.context_length, args.max_games)


def compute_loss(model, batch):
    """One batch: forward(), then loss() with the target moves."""
    X, y = batch
    predicted_moves = model(X)  # (batch, time, vocabulary)
    return model.loss(predicted_moves, y)


def make_optimizer(model, lr):
    """Keep the original AdamW settings and decay on all parameters."""
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)


def save_checkpoint(model, path, epoch):
    """Keep the same format so model.load_model() can read old and new files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'config': asdict(model.config),
        'model': model.state_dict(),
        'tokens': TOKENS,
        'epoch': epoch,
    }, path)


def train(args):
    torch.manual_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = ChessTransformer(ModelConfig(context_length=args.context_length)).to(device)
    print(f'{sum(p.numel() for p in model.parameters()):,} parameters on {device}')

    dataset = make_dataset(args)
    # The dataset streams games; use one worker to avoid reading duplicates.
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate_games)
    optimizer = make_optimizer(model, args.lr)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, total_tokens = 0.0, 0

        for step, batch in enumerate(loader, 1):
            batch = [tensor.to(device) for tensor in batch]

            optimizer.zero_grad(set_to_none=True)
            loss = compute_loss(model, batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            # Weight the average by real moves, excluding padding.
            num_tokens = batch[1].ne(PAD).sum().item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

            if step % LOG_EVERY == 0:
                print(f'Epoch {epoch}, batch {step}, loss {total_loss / total_tokens:.4f}')

        if total_tokens == 0:
            raise ValueError('No training moves were found in the selected games.')

        save_checkpoint(model, args.checkpoint, epoch)
        print(f'Epoch {epoch}: loss {total_loss / total_tokens:.4f}; saved {args.checkpoint}')


# -- optional command-line overrides --
def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('Must be a positive integer.')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA_PATH)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT_PATH)
    parser.add_argument('--epochs', type=positive_int, default=EPOCHS)
    parser.add_argument('--batch-size', type=positive_int, default=BATCH_SIZE)
    parser.add_argument('--max-games', type=positive_int, default=MAX_GAMES)
    parser.add_argument('--context-length', type=positive_int, default=CONTEXT_LENGTH)
    parser.add_argument('--lr', type=float, default=LR)
    args = parser.parse_args()
    if not 0 < args.lr < float('inf'):
        parser.error('--lr must be finite and positive')
    if not args.data.is_file():
        parser.error(f'Dataset not found: {args.data}')
    train(args)




# -- Jupyter/HPC experiment harness --
class SelectedGames(ChessGames):
    """Stream specified source rows, with whole games assigned to one split."""

    def __init__(self, path, context_length, row_indices):
        self.path = Path(path)
        self.context_length = context_length
        self.rows = set(int(i) for i in row_indices)

    def __iter__(self):
        if not self.rows:
            return
        last = max(self.rows)
        row = 0
        with pq.ParquetFile(self.path) as source:
            for batch in source.iter_batches(batch_size=256, columns=['moves_uci']):
                for moves in batch.column(0).to_pylist():
                    if row > last:
                        return
                    selected = row in self.rows
                    row += 1
                    if not selected:
                        continue
                    if not moves:
                        raise ValueError(f'Empty game at source row {row - 1}.')
                    try:
                        ids = [BOS] + [MOVE_TO_ID[m] for m in moves[:self.context_length]]
                    except KeyError as exc:
                        raise ValueError(f'Unknown UCI token at row {row - 1}: {exc}') from exc
                    yield torch.tensor(ids[:-1]), torch.tensor(ids[1:])


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate_loader(model, loader, device):
    """Token-weighted cross entropy and unfiltered top-1 next-move accuracy."""
    was_training = model.training
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    try:
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            valid = y.ne(PAD)
            n = valid.sum().item()
            total_loss += model.loss(logits, y).item() * n
            correct += ((logits.argmax(-1) == y) & valid).sum().item()
            count += n
    finally:
        model.train(was_training)
    if not count:
        raise ValueError('Evaluation split contains no target moves.')
    return {'loss': total_loss / count, 'accuracy': correct / count, 'tokens': count}


def record_diagnostics(model, probe, device):
    """Fixed-batch layer profiles, using the same examples at every snapshot.

    Correlation: cosine similarity of centered, mean-pooled game vectors.
    Stream gradient: RMS dL/dx over non-padding positions at each depth.
    Weight gradients: RMS gradients of each block's feed-forward matrices.
    The probe backward pass does not update weights or optimizer state.
    """
    import numpy as np

    X, y = [t.to(device) for t in probe]
    valid = X.ne(PAD)
    streams, handles = [], []
    was_training = model.training

    def capture_input(module, inputs):
        x = inputs[0]
        x.retain_grad()
        streams.append(x)

    def capture_output(module, inputs, output):
        output.retain_grad()
        streams.append(output)

    handles.append(model.transformer.register_forward_pre_hook(capture_input))
    for block in model.transformer.layers:
        handles.append(block.register_forward_hook(capture_output))
    model.eval()
    model.zero_grad(set_to_none=True)
    try:
        with torch.enable_grad():
            loss = model.loss(model(X), y)
            loss.backward()
        correlation, stream_rms = [], []
        for x in streams:
            pooled = (x.detach() * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
            centered = pooled - pooled.mean(-1, keepdim=True)
            normalized = torch.nn.functional.normalize(centered, dim=-1)
            similarities = normalized @ normalized.T
            off_diagonal = ~torch.eye(len(pooled), dtype=torch.bool, device=device)
            correlation.append(similarities[off_diagonal].mean().item() if len(pooled) > 1 else float('nan'))
            stream_rms.append(x.grad[valid].square().mean().sqrt().item())
        first, second = [], []
        for block in model.transformer.layers:
            first.append(block.linear1.weight.grad.square().mean().sqrt().item())
            second.append(block.linear2.weight.grad.square().mean().sqrt().item())
        return {
            'sample_correlation': np.asarray(correlation).tolist(),
            'stream_grad_rms': stream_rms,
            'linear1_grad_rms': first,
            'linear2_grad_rms': second,
        }
    finally:
        for handle in handles:
            handle.remove()
        model.zero_grad(set_to_none=True)
        model.train(was_training)


def run_experiment(args, split_rows, device=None, epoch_callback=None):
    """Notebook entry point; train through this file and persist each epoch.

    args: data, checkpoint, output_dir, epochs, batch_size, context_length, lr,
    seed, diagnostics, diagnostic_every. split_rows: train/validation/test row IDs.
    The final checkpoint uses the existing save_checkpoint() format.
    """
    import csv
    import json
    import time

    if args.epochs < 1 or args.batch_size < 1 or args.context_length < 1:
        raise ValueError('Epochs, batch size, and context length must be positive.')
    if not 0 < args.lr < float('inf'):
        raise ValueError('Learning rate must be finite and positive.')
    if args.diagnostics and args.diagnostic_every < 1:
        raise ValueError('diagnostic_every must be positive.')
    sets = {k: set(int(i) for i in split_rows[k]) for k in ('train', 'validation', 'test')}
    if any(not s for s in sets.values()):
        raise ValueError('All three splits must contain games.')
    if any(len(sets[k]) != len(split_rows[k]) for k in sets):
        raise ValueError('Duplicate row indices in a split.')
    if sets['train'] & sets['validation'] or sets['train'] & sets['test'] or sets['validation'] & sets['test']:
        raise ValueError('Training, validation, and test rows must be disjoint.')
    with pq.ParquetFile(args.data) as source:
        total = source.metadata.num_rows
    if any(min(s) < 0 or max(s) >= total for s in sets.values()):
        raise ValueError('Split indices are outside the dataset.')

    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    torch.manual_seed(args.seed)
    model = ChessTransformer(ModelConfig(context_length=args.context_length)).to(device)
    # Keep padded tensors dense for consistent diagnostic hooks across PyTorch versions.
    model.transformer.use_nested_tensor = False
    loaders = {k: DataLoader(SelectedGames(args.data, args.context_length, rows),
                             batch_size=args.batch_size, collate_fn=collate_games, num_workers=0)
               for k, rows in split_rows.items()}
    optimizer = make_optimizer(model, args.lr)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history, batch_losses, snapshots = [], [], []
    global_step = 0
    probe_rows = sorted(sets['train'])[:min(8, len(sets['train']))]
    probe_loader = DataLoader(SelectedGames(args.data, args.context_length, probe_rows),
                              batch_size=len(probe_rows), collate_fn=collate_games)
    probe = next(iter(probe_loader)) if args.diagnostics else None
    if args.diagnostics:
        snapshots.append({'step': 0, 'epoch': 0, **record_diagnostics(model, probe, device)})
    _sync(device)
    wall_start = time.perf_counter()

    def persist():
        with (output_dir / 'history.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        (output_dir / 'diagnostics.json').write_text(json.dumps(snapshots, indent=2))

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, correct, tokens = 0.0, 0, 0
        _sync(device)
        epoch_start = time.perf_counter()
        for X, y in loaders['train']:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(X)
            loss = model.loss(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss at epoch {epoch}, step {global_step + 1}.')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            valid = y.ne(PAD)
            n = valid.sum().item()
            total_loss += loss.item() * n
            correct += ((logits.detach().argmax(-1) == y) & valid).sum().item()
            tokens += n
            global_step += 1
            batch_losses.append(loss.item())
            if args.diagnostics and global_step % args.diagnostic_every == 0:
                snapshots.append({'step': global_step, 'epoch': epoch,
                                  **record_diagnostics(model, probe, device)})
        _sync(device)
        train_seconds = time.perf_counter() - epoch_start
        if not tokens:
            raise ValueError('Training split contains no target moves.')
        evaluation_start = time.perf_counter()
        validation = evaluate_loader(model, loaders['validation'], device)
        _sync(device)
        validation_seconds = time.perf_counter() - evaluation_start
        if args.diagnostics and (not snapshots or snapshots[-1]['step'] != global_step):
            snapshots.append({'step': global_step, 'epoch': epoch,
                              **record_diagnostics(model, probe, device)})
        row = {
            'epoch': epoch, 'step': global_step,
            'train_loss': total_loss / tokens, 'train_accuracy': correct / tokens,
            'validation_loss': validation['loss'], 'validation_accuracy': validation['accuracy'],
            'train_seconds': train_seconds, 'validation_seconds': validation_seconds,
        }
        history.append(row)
        save_checkpoint(model, Path(args.checkpoint), epoch)
        persist()
        print(f"Epoch {epoch:3d}/{args.epochs}: loss={row['train_loss']:.4f}, "
              f"accuracy={row['train_accuracy']:.2%}, val_loss={row['validation_loss']:.4f}, "
              f"val_accuracy={row['validation_accuracy']:.2%}, train={train_seconds:.2f}s", flush=True)
        if epoch_callback:
            epoch_callback(row)

    _sync(device)
    training_wall_seconds = time.perf_counter() - wall_start
    test_start = time.perf_counter()
    test = evaluate_loader(model, loaders['test'], device)
    _sync(device)
    summary = {
        'test_accuracy': test['accuracy'], 'test_loss': test['loss'],
        'final_train_accuracy': history[-1]['train_accuracy'],
        'final_validation_accuracy': history[-1]['validation_accuracy'],
        'total_train_seconds': sum(r['train_seconds'] for r in history),
        'training_wall_seconds': training_wall_seconds,
        'test_seconds': time.perf_counter() - test_start,
        'checkpoint': str(args.checkpoint), 'seed': args.seed,
        'games': {k: len(v) for k, v in sets.items()},
        'accuracy_definition': 'Unfiltered top-1 recorded next-move match, padding excluded',
        'train_timing': 'Training data loading, updates, and any in-loop diagnostic probes; validation and saving excluded',
    }
    result = {'history': history, 'batch_loss': batch_losses, 'diagnostics': snapshots, 'summary': summary}
    (output_dir / 'results.json').write_text(json.dumps(result, indent=2))
    print(f"Final test accuracy: {test['accuracy']:.2%}; total training: {summary['total_train_seconds'] / 60:.2f} min")
    print(f'Weights saved: {args.checkpoint}')
    return model, result


if __name__ == '__main__':
    main()

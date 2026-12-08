"""Shared fair training/evaluation engine. Model-specific train.py files stay small."""
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .actions import ACTIONS
from .data import PositionImages


@dataclass
class TrainConfig:
    data: str = 'vision_data'
    output: str = 'vision_runs/main'
    epochs: int = 8
    batch_size: int = 32
    workers: int = 0
    lr: float = 3e-4
    weight_decay: float = .05
    smoothing: float = .05
    warmup_fraction: float = .1
    patience: int = 3
    clip: float = 1.0
    seed: int = 42
    augment: bool = True
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    schedule: bool = True


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(1)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def hardware(device):
    """Record the notebook's selected device for reproducibility."""
    if device.type == 'cuda':
        return {'gpu': torch.cuda.get_device_name(device),
                'cuda_runtime': torch.version.cuda, 'torch': str(torch.__version__)}
    return {'gpu': None, 'torch': str(torch.__version__)}


def loader(dataset, config, shuffle=False):
    return DataLoader(dataset, batch_size=config.batch_size, shuffle=shuffle,
                      num_workers=config.workers, pin_memory=config.device.startswith('cuda'),
                      worker_init_fn=seed_worker,
                      generator=torch.Generator().manual_seed(config.seed),
                      persistent_workers=config.workers > 0)


def to_device(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def batch_metrics(logits, batch):
    target = batch['target']
    raw = logits.argmax(-1)
    constrained = logits.masked_fill(~batch['legal'], -1e9)
    correct = constrained.argmax(-1).eq(target)
    top3 = constrained.topk(3, dim=-1).indices.eq(target[:, None]).any(-1)
    raw_correct = raw.eq(target)
    invalid = ~batch['legal'].gather(1, raw[:, None]).squeeze(1)
    return torch.stack([correct.sum(), top3.sum(), raw_correct.sum(), invalid.sum()]).detach().cpu().numpy()


def evaluate(model, batches, device):
    model.eval()
    total_loss, count = 0.0, 0
    counts = np.zeros(4)
    with torch.no_grad():
        for batch in batches:
            batch = to_device(batch, device)
            logits = model(batch['image'], batch['meta'])
            n = len(batch['target'])
            total_loss += nn.functional.cross_entropy(logits, batch['target']).item() * n
            counts += batch_metrics(logits, batch)
            count += n
    if not count:
        raise ValueError('Empty evaluation split.')
    return dict(loss=total_loss / count, accuracy=float(counts[0] / count), top3=float(counts[1] / count),
                raw_accuracy=float(counts[2] / count), invalid_rate=float(counts[3] / count), positions=count)


def make_optimizer(model, config):
    # Biases and normalization vectors are not decayed; matrices are.
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (decay if p.ndim >= 2 and 'embedding' not in name else no_decay).append(p)
    return torch.optim.AdamW([{'params': decay, 'weight_decay': config.weight_decay},
                              {'params': no_decay, 'weight_decay': 0.0}], lr=config.lr)


def save_weights(model, kind, path, epoch, config, manifest, metrics):
    state = model.adapter_state() if kind == 'generalist' else {k: v.detach().cpu() for k, v in model.state_dict().items()}
    metadata = {'kind': kind, 'format': 'vision-chess-v1', 'train_config': asdict(config),
               'dataset_hash': manifest['dataset_hash'], 'validation': metrics,
               'adapter_only': kind == 'generalist'}
    # PyTorch 1.13's restricted loader cannot decode pickle BINFLOAT. Keep all
    # non-tensor metadata in JSON strings, so safe loading also works on older PyTorch builds.
    payload = {'config': json.dumps(asdict(model.config)), 'model': state,
               'tokens': ACTIONS, 'epoch': epoch, 'metadata_json': json.dumps(metadata)}
    temporary = path.with_suffix('.partial')
    torch.save(payload, temporary)
    temporary.replace(path)


def read_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    checkpoint['config'] = json.loads(checkpoint['config'])
    checkpoint.update(json.loads(checkpoint.pop('metadata_json')))
    return checkpoint


def load_weights(path, device='cpu'):
    checkpoint = read_checkpoint(path)
    if checkpoint.get('format') != 'vision-chess-v1' or checkpoint['tokens'] != ACTIONS:
        raise ValueError('Wrong vision checkpoint or vocabulary.')
    if checkpoint['kind'] == 'specialist':
        from .specialist.model import Specialist, ModelConfig
        model = Specialist(ModelConfig(**checkpoint['config']))
        model.load_state_dict(checkpoint['model'])
    else:
        from .generalist.model import Generalist, ModelConfig
        model = Generalist(ModelConfig(**checkpoint['config']))
        expected = set(model.adapter_state())
        if set(checkpoint['model']) != expected:
            raise ValueError('Incomplete or incompatible LoRA/head checkpoint.')
        model.load_state_dict(checkpoint['model'], strict=False)
    return model.to(device).eval(), checkpoint


def train_model(model, kind, config):
    if config.epochs < 1 or config.batch_size < 1:
        raise ValueError('Positive epochs and batch size required.')
    seed_all(config.seed)
    device = torch.device(config.device)
    info = hardware(device)
    output = Path(config.output) / kind
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'best.pt').exists() or (output / 'history.csv').exists():
        raise FileExistsError(f'{output} contains an earlier run. Choose a new output path.')
    train_set = PositionImages(config.data, 'train', augment=config.augment)
    val_set = PositionImages(config.data, 'validation')
    train_loader = loader(train_set, config, True)
    val_loader = loader(val_set, config)
    model.to(device)
    optimizer = make_optimizer(model, config)
    total_steps = len(train_loader) * config.epochs
    warmup = max(1, int(total_steps * config.warmup_fraction))
    def multiplier(step):
        if not config.schedule:
            return 1.0
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1, (step - warmup) / max(1, total_steps - warmup))
        return .1 + .9 * .5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    # Use standard FP32 training for a portable notebook workflow.
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f'{kind}: {trainable:,}/{total:,} parameters trainable; {info}', flush=True)
    (output / 'settings.json').write_text(json.dumps({'training': asdict(config), 'model': asdict(model.config),
        'hardware': info, 'trainable_parameters': trainable, 'total_parameters': total}, indent=2))
    history, step_history = [], []
    best_loss, stale, step = float('inf'), 0, 0
    started = time.perf_counter()
    reason = 'epoch_limit'
    for epoch in range(1, config.epochs + 1):
        model.train()
        counts, total_loss, n_seen = np.zeros(4), 0.0, 0
        sync(device)
        begin = time.perf_counter()
        for batch in train_loader:
            batch = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch['image'], batch['meta'])
            loss = model.loss(logits, batch['target'], config.smoothing)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss. Check LR and data.')
            loss.backward()
            grad = nn.utils.clip_grad_norm_(model.parameters(), config.clip)
            optimizer.step()
            lr = optimizer.param_groups[0]['lr']
            scheduler.step()
            n = len(batch['target'])
            counts += batch_metrics(logits.detach(), batch)
            total_loss += loss.item() * n
            n_seen += n
            step += 1
            if step % 10 == 0 or step == 1:
                step_history.append(dict(step=step, loss=loss.item(), lr=lr, gradient_norm=float(grad)))
        sync(device)
        seconds = time.perf_counter() - begin
        val_start = time.perf_counter()
        validation = evaluate(model, val_loader, device)
        sync(device)
        val_seconds = time.perf_counter() - val_start
        row = dict(epoch=epoch, step=step, train_loss=total_loss / n_seen,
            train_accuracy=counts[0] / n_seen, train_top3=counts[1] / n_seen,
            train_raw_accuracy=counts[2] / n_seen, train_invalid_rate=counts[3] / n_seen,
            validation_loss=validation['loss'], validation_accuracy=validation['accuracy'],
            validation_top3=validation['top3'], validation_raw_accuracy=validation['raw_accuracy'],
            train_seconds=seconds, validation_seconds=val_seconds, lr=lr)
        history.append(row)
        with (output / 'history.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        (output / 'steps.json').write_text(json.dumps(step_history))
        if validation['loss'] < best_loss - 1e-4:
            best_loss, stale = validation['loss'], 0
            save_weights(model, kind, output / 'best.pt', epoch, config, train_set.manifest, validation)
        else:
            stale += 1
        print(f"{kind} epoch {epoch}/{config.epochs}: loss {row['train_loss']:.4f}, "
              f"acc {row['train_accuracy']:.2%}, val_loss {validation['loss']:.4f}, "
              f"val_acc {validation['accuracy']:.2%}, train {seconds:.1f}s", flush=True)
        if stale >= config.patience:
            reason = 'early_stopping'
            break
    if not history:
        raise RuntimeError('No training epoch completed. Check the selected data and epoch settings.')
    checkpoint = read_checkpoint(output / 'best.pt')
    model.load_state_dict(checkpoint['model'], strict=kind != 'generalist')
    summary = dict(kind=kind, completed_epochs=len(history), best_epoch=checkpoint['epoch'],
        best_validation=checkpoint['validation'], train_seconds=sum(r['train_seconds'] for r in history),
        wall_seconds=time.perf_counter() - started, stop_reason=reason, trainable_parameters=trainable,
        total_parameters=total, dataset_hash=train_set.manifest['dataset_hash'], hardware=info)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    from .plots import plot_training
    plot_training(output)
    return summary

"""Evaluate both selected checkpoints once, after all validation-only tuning."""
import hashlib
import json
from pathlib import Path
import time

import torch

from .data import PositionImages
from .engine import TrainConfig, evaluate, hardware, load_weights, loader, read_checkpoint


def finalize(data, output, device='cuda', batch_size=32, workers=2):
    output = Path(output)
    result_path = output / 'final_test.json'
    if result_path.exists():
        raise FileExistsError('Final test already recorded for this run. Do not tune on it.')
    lock = output / 'test_started.json'
    if lock.exists():
        raise RuntimeError('This run already began test evaluation. Inspect its saved artifacts before retrying.')
    test = PositionImages(data, 'test')
    config = TrainConfig(data=str(data), output=str(output), device=device, batch_size=batch_size, workers=workers)
    info = hardware(torch.device(device))
    checkpoints = {kind: output / kind / 'best.pt' for kind in ('specialist', 'generalist')}
    summaries = {}
    for kind, path in checkpoints.items():
        if not path.exists():
            raise FileNotFoundError(path)
        saved = read_checkpoint(path)
        if saved['dataset_hash'] != test.manifest['dataset_hash']:
            raise ValueError(f'{kind} checkpoint belongs to another dataset.')
        summaries[kind] = json.loads((output / kind / 'summary.json').read_text())
    # Preflight both checkpoint constructions before opening the final test gate.
    for path in checkpoints.values():
        model, _ = load_weights(path, 'cpu')
        del model
    lock.write_text(json.dumps({'started': time.time(), 'dataset_hash': test.manifest['dataset_hash']}))
    results = {}
    for kind, path in checkpoints.items():
        model, checkpoint = load_weights(path, device)
        start = time.perf_counter()
        scores = evaluate(model, loader(test, config), torch.device(device))
        scores.update(train_hours=summaries[kind]['wall_seconds'] / 3600,
                      parameters=summaries[kind]['total_parameters'],
                      trained_parameters=summaries[kind]['trainable_parameters'],
                      selected_epoch=checkpoint['epoch'],
                      evaluation_seconds=time.perf_counter() - start,
                      weights_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        results[kind] = scores
        del model
        if device.startswith('cuda'):
            torch.cuda.empty_cache()
    payload = {'results': results, 'dataset_hash': test.manifest['dataset_hash'], 'hardware': info,
        'metric': 'Recorded human next-move match; common rules-based legal mask; raw accuracy also reported',
        'scope': 'Synthetic digital boards, white at bottom; no claim of real-photo recognition or Elo'}
    result_path.write_text(json.dumps(payload, indent=2))
    from .tables import write_comparison
    write_comparison(results, output / 'comparison.csv')
    from .plots import plot_comparison
    plot_comparison(results, output)
    print(json.dumps(payload, indent=2))
    return payload

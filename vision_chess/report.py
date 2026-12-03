"""Build a report from measured artifacts; never generate pretend results."""
import json
from pathlib import Path


def report(output='vision_runs/main'):
    output = Path(output)
    final = output / 'final_test.json'
    if not final.exists():
        raise FileNotFoundError('No final results yet. Run the gated final evaluation after tuning.')
    data = json.loads(final.read_text())
    lines = ['# Measured final results', '',
        '| Model | Test top-1 | Test top-3 | Raw top-1 | Raw illegal rate | Trainable / total parameters | Wall hours | Selected epoch |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for kind, r in data['results'].items():
        lines.append(f"| {kind} | {r['accuracy']:.2%} | {r['top3']:.2%} | {r['raw_accuracy']:.2%} | {r['invalid_rate']:.2%} | {r['trained_parameters']:,} / {r['parameters']:,} | {r['train_hours']:.3f} | {r['selected_epoch']} |")
    lines += ['', 'Primary accuracy uses the same rules-based legal mask. Raw metrics expose performance without it.',
        '', 'Dataset fingerprint: `' + data['dataset_hash'] + '`.', '',
        'Hardware: `' + json.dumps(data['hardware']) + '`.', '',
        '![Comparison](comparison.png)', '',
        '![Specialist curves](specialist/training_curves.png)', '',
        '![Generalist curves](generalist/training_curves.png)']
    lines += ['', '## Discussion to complete', '',
        'Explain the measured differences, data/compute limits, and the evidence supporting each design choice. Do not replace this with unsupported performance claims.']
    path = output / 'RESULTS.md'
    path.write_text('\n'.join(lines) + '\n')
    print(path)
    return path

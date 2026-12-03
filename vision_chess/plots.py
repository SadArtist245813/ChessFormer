"""Real measured curves only: epoch profiles and step diagnostics in a 2x4 layout."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
from .tables import numeric_columns


def plot_training(folder):
    folder = Path(folder)
    h = numeric_columns(folder / 'history.csv')
    records = json.loads((folder / 'steps.json').read_text())
    steps = {key: [row[key] for row in records] for key in records[0]}
    fig, axes = plt.subplots(2, 4, figsize=(20, 8.5), constrained_layout=True)
    for ax, name, title, ylabel in [
        (axes[0, 0], 'loss', 'Training and validation loss', 'Cross entropy'),
        (axes[0, 1], 'accuracy', 'Legal next-move top-1', 'Accuracy'),
        (axes[0, 2], 'top3', 'Legal next-move top-3', 'Accuracy'),
        (axes[0, 3], 'raw_accuracy', 'Unfiltered top-1', 'Accuracy')]:
        ax.plot(h['epoch'], h['train_' + name], label='train', color='#4f8fdc')
        ax.plot(h['epoch'], h['validation_' + name], label='validation', color='#0b3d80')
        ax.set(title=title, xlabel='Epoch', ylabel=ylabel)
        ax.legend(frameon=False)
    axes[1, 0].bar(h['epoch'], h['train_seconds'], label='train', color='#4f8fdc')
    axes[1, 0].bar(h['epoch'], h['validation_seconds'], bottom=h['train_seconds'], label='validation', color='#9ec5ef')
    axes[1, 0].set(title='Time per epoch', xlabel='Epoch', ylabel='Seconds')
    axes[1, 0].legend(frameon=False)
    axes[1, 1].plot(steps['step'], steps['loss'], color='#4f8fdc')
    axes[1, 1].set(title='Training batch loss', xlabel='Optimizer step', ylabel='Smoothed-target CE')
    axes[1, 2].plot(steps['step'], steps['gradient_norm'], color='#4f8fdc')
    axes[1, 2].set(title='Gradient norm before clipping', xlabel='Optimizer step', ylabel='L2 norm')
    axes[1, 3].plot(steps['step'], steps['lr'], color='#4f8fdc')
    axes[1, 3].set(title='Warmup and cosine learning rate', xlabel='Optimizer step', ylabel='Learning rate')
    for ax in axes.flat:
        ax.grid(alpha=.25)
    fig.suptitle(folder.name + ': image-based next-move prediction')
    fig.savefig(folder / 'training_curves.png', dpi=150)
    plt.close(fig)


def plot_comparison(results, output):
    names = list(results)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for ax, metric, title in [(axes[0], 'accuracy', 'Test top-1'), (axes[1], 'top3', 'Test top-3'),
                              (axes[2], 'train_hours', 'Training wall hours')]:
        ax.bar(names, [results[k][metric] for k in names], color=['#4f8fdc', '#0b3d80'])
        ax.set_title(title)
        ax.grid(axis='y', alpha=.25)
    fig.savefig(Path(output) / 'comparison.png', dpi=150)
    plt.close(fig)

"""Export image comparisons and evaluation figures for the README."""
import json
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

MODES = ('none', 'gray_world', 'clahe', 'both')
LABELS = {'none': 'Original', 'gray_world': 'Gray World', 'clahe': 'CLAHE', 'both': 'Gray World + CLAHE'}


def save_comparison(images, question, answers, path, source='Qwen3-VL'):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(images), figsize=(5 * len(images), 6), squeeze=False)
    for ax, (mode, image) in zip(axes[0], images.items()):
        ax.imshow(image)
        ax.set_title(LABELS[mode])
        ax.axis('off')
        if mode in answers:
            ax.text(.5, -.04, fill(answers[mode], 48), transform=ax.transAxes,
                    ha='center', va='top', fontsize=9, wrap=True)
    fig.suptitle(fill(f'{source}: {question}', 95), fontsize=13)
    fig.tight_layout(rect=(0, .08, 1, .9))
    fig.savefig(path, dpi=140, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path


def save_evaluation_charts(results, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if not results:
        raise ValueError('No evaluation results')
    demo = any(r['dry_run'] for r in results)
    if any(r['dry_run'] != demo for r in results):
        raise ValueError('Do not mix random and model results')
    title = 'Random baseline (synthetic demo)' if demo else 'Zero-shot Qwen3-VL'
    names = [LABELS[r['enhance']] for r in results]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(results))
    accuracy = [r['accuracy'] * 100 for r in results]
    bars = ax.bar(x, accuracy, color='#397b91')
    ax.bar_label(bars, fmt='%.1f%%', padding=3)
    ax.axhline(results[0]['chance']*100, linestyle='--', color='gray', label='Chance')
    ax.set(xticks=x, xticklabels=names, ylabel='Accuracy (%)', ylim=(0, 110), title=title)
    ax.legend()
    fig.tight_layout(); fig.savefig(folder/'accuracy_comparison.png', dpi=140); plt.close(fig)
    classes = sorted(set().union(*(r['per_class_accuracy'] for r in results)))
    fig, ax = plt.subplots(figsize=(max(8, len(classes)*1.1), 4.5))
    x = np.arange(len(classes)); width = .8 / len(results)
    for i, r in enumerate(results):
        ax.bar(x + (i-(len(results)-1)/2)*width,
               [100*r['per_class_accuracy'].get(c, np.nan) for c in classes], width, label=names[i])
    ax.set(xticks=x, xticklabels=classes, ylabel='Accuracy (%)', ylim=(0, 105), title=title+' — by class')
    ax.tick_params(axis='x', labelrotation=35); ax.legend()
    fig.tight_layout(); fig.savefig(folder/'per_class_accuracy.png', dpi=140); plt.close(fig)
    return [folder/'accuracy_comparison.png', folder/'per_class_accuracy.png']

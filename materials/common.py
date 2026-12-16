"""Shared paths, styling and helpers for the A02 report materials."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault('CIFAR_DATA', str(REPO.parent))
WORK = REPO.parent
OUT = Path(os.environ.get('A02_MATERIALS', WORK / 'A02_汇报素材'))
RUNS = WORK / 'runs_unified'
DIRS = ['00_任务与分工', '01_环境与模型', '02_样本清单', '03_算法与公式', '04_原始结果', '05_汇总与分析',
        '06_案例图', '07_界面截图', '08_演示', '09_来源与复核']
D = {n[:2]: OUT / n for n in DIRS}
for p in D.values():
    p.mkdir(parents=True, exist_ok=True)

DATASETS = [('mnist', 'MNIST', 10), ('cifar10', 'CIFAR-10', 10), ('cifar100', 'CIFAR-100', 100)]
LABEL = {k: v for k, v, _ in DATASETS}
ARCHS = ['cnn', 'resnet18_narrow', 'vit_conv64']
ARCH_LABEL = {'cnn': 'CNN', 'resnet18_narrow': 'ResNet18-narrow', 'vit_conv64': 'ViT-conv64'}
ORDER = ['A01', 'A02', 'IFGSM', 'A03', 'A04', 'A05', 'A06', 'A07', 'A08']
NAME = {'A01': 'FGSM', 'A02': 'PGD', 'IFGSM': 'I-FGSM', 'A03': 'MI-FGSM', 'A04': 'DeepFool',
        'A05': 'C&W-L2', 'A06': 'SparseFool', 'A07': 'Square Attack', 'A08': 'HopSkipJump'}
NORM = {'A01': 'linf', 'A02': 'linf', 'IFGSM': 'linf', 'A03': 'linf', 'A07': 'linf',
        'A04': 'l2', 'A05': 'l2', 'A08': 'l2', 'A06': 'l0_pixel'}
NORM_LABEL = {'linf': 'L∞（/255）', 'l2': 'L2', 'l0_pixel': 'L0（像素数）'}
LEVELS = {'linf': [1, 2, 4, 8, 16], 'l2': [0.25, 0.5, 1.0, 1.5, 2.0], 'l0_pixel': [1, 3, 5, 10, 20]}
GOAL_LABEL = {'U': 'U 接受且错分', 'T': 'T 接受且为指定类', 'R': 'R 拒识'}
# Reference categorical palette, fixed per method (colour follows the entity).
SLOT = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
COLOR = {'A01': SLOT[0], 'A02': SLOT[1], 'IFGSM': SLOT[2], 'A03': SLOT[3], 'A07': SLOT[4],
         'A04': SLOT[5], 'A05': SLOT[6], 'A08': SLOT[7], 'A06': '#4a4a4a'}
MARK = {'A01': 'o', 'A02': 's', 'IFGSM': '^', 'A03': 'D', 'A07': 'v', 'A04': 'o', 'A05': 's',
        'A08': '^', 'A06': 'o'}
OUTCOME = [('accepted_correct', '接受且正确', '#257de0'), ('accepted_wrong', '接受但错分', '#f47230'),
           ('rejected', '拒识', '#6a4ce2'), ('none', '无有效候选/越界', '#b8b8b8')]
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'

plt.rcParams.update({
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'], 'axes.unicode_minus': False,
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'axes.edgecolor': '#999999',
    'axes.labelcolor': TEXT, 'xtick.color': TEXT2, 'ytick.color': TEXT2, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'axes.spines.top': False,
    'axes.spines.right': False, 'lines.linewidth': 2, 'lines.markersize': 5, 'legend.frameon': False,
    'svg.fonttype': 'none', 'figure.dpi': 100, 'savefig.dpi': 220, 'savefig.bbox': 'tight'})

ASSETS = []


def save(fig, folder, name, data=None, caption='', source=''):
    """Write PNG + SVG and the plotted rows as CSV; register in assets."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f'{name}.png')
    fig.savefig(folder / f'{name}.svg')
    plt.close(fig)
    if data is not None:
        write_csv(folder / f'{name}.csv', data)
    ASSETS.append(dict(figure=name, path=str((folder / f'{name}.png').relative_to(OUT)),
                       data=f'{name}.csv' if data is not None else '', caption=caption, source=source,
                       simulated='否'))


def write_csv(path, rows, columns=None):
    rows = list(rows)
    cols = columns or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator='\n', extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')


def flush_assets(tag):
    if ASSETS:
        write_csv(D['09'] / f'assets_{tag}.csv', ASSETS)


def wilson(s, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = s / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()

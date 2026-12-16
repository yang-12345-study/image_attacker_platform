"""Run from cifar_models with python -m blackbox. See blackbox/README.md."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import torch

from evaluate import ARCHS, CHECKPOINTS, load
from .data import sample_ids, test_data
from .experiment import evaluate_image


def save_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf8')
    temporary.replace(path)


def run(args):
    from .report import report

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    n = args.dataset
    model, info, weights = load(args.model, n, args.checkpoint)
    x, y, names = test_data(n, args.extracted)
    if list(names) != info['labels']:
        raise ValueError('CIFAR label order does not match the model')
    ids = sample_ids(y, n, args.per_class)
    source = Path(__file__).parent
    files = [*source.glob('*.py'), *(source.parent / f for f in
             ('cifar.py', 'evaluate.py', 'train_classifiers.py'))]
    config = dict(dataset=n, model=args.model, checkpoint=args.checkpoint, epoch=info['epoch'],
                  weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                  code_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files
                               if f.name != 'report.py'},
                  seed=42, threshold=args.threshold, repeats=2, threads=4,
                  timeout_s=60, max_queries=args.max_queries, sample_ids=ids,
                  torch=str(torch.__version__), numpy=np.__version__, platform=platform.platform())
    root = args.out or Path('runs') / f'blackbox_{n}_{args.model}_{args.checkpoint}_{len(ids)}'
    parts = root / 'parts'
    manifest = root / 'config.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf8')) != config:
            raise ValueError('Configuration, code or weights changed. Use a new --out directory.')
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError('Choose an empty output directory')
        root.mkdir(parents=True, exist_ok=True)
        save_json(manifest, config)
    parts.mkdir(exist_ok=True)
    with torch.inference_mode():
        for _ in range(3):
            model(x[ids[0]:ids[0]+1].float() / 255)
    for position, idx in enumerate(ids, 1):
        dest = parts / f'{idx:05}.json'
        if dest.exists():
            result = json.loads(dest.read_text(encoding='utf8'))
        else:
            result = evaluate_image(model, x[idx:idx+1].float() / 255, int(y[idx]), idx, config)
            save_json(dest, result)
        clean, calls, rows = result
        if (clean['sample_id'] != idx or clean['y'] != int(y[idx]) or len(rows) != 60
                or len(calls) != clean['eligible'] * 36):
            raise ValueError(f'Invalid checkpoint: {dest}')
        print(f'{position}/{len(ids)} sample={idx} calls={len(calls)}', flush=True)
    report(root, config)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=(10, 100), type=int, default=10)
    p.add_argument('--model', choices=ARCHS, default='cnn')
    p.add_argument('--checkpoint', choices=CHECKPOINTS, default='epoch200')
    p.add_argument('--per-class', type=int, default=1)
    p.add_argument('--threshold', type=float, default=0.60)
    p.add_argument('--max-queries', type=int, default=1000)
    p.add_argument('--extracted', type=Path, help='Parent of the official unpacked CIFAR folders')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    if not (0 <= args.threshold <= 1 and 1 <= args.max_queries <= 1000):
        p.error('Expected threshold in [0, 1] and max-queries in [1, 1000]')
    return args


if __name__ == '__main__':
    run(parse_args())

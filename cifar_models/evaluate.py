import argparse
import csv
import hashlib

import torch

from cifar import archive, ROOT
from train_classifiers import load_model, accuracy, models

ARCHS = tuple(models)
CHECKPOINTS = ('best', 'epoch200')


def load(arch, n, checkpoint='best'):
    if arch not in ARCHS or n not in (10, 100) or checkpoint not in CHECKPOINTS:
        raise ValueError((arch, n, checkpoint))
    directory = 'baseline' if arch == 'cnn' else 'classifiers'
    filename = ('' if arch == 'cnn' else arch + '_') + f'cifar{n}.pt'
    path = ROOT / (directory if checkpoint == 'best' else 'epoch200') / filename
    model, info = load_model(path)
    if (info['arch'], info['classes'], info['max_epochs']) != (arch, n, 200):
        raise ValueError(f'Checkpoint metadata mismatch: {path}')
    if checkpoint == 'epoch200' and info['epoch'] != 200:
        raise ValueError(f'Expected epoch 200: {path}')
    return model, info, path


def evaluate(datasets, architectures, output, checkpoint='best'):
    rows = []
    for n in datasets:
        x, y, names = archive(n)
        for arch in architectures:
            model, info, path = load(arch, n, checkpoint)
            if list(names) != info['labels']:
                raise ValueError(f'Label order mismatch: {path}')
            score = accuracy(model, x, y, torch.arange(len(y)))
            row = dict(dataset=f'CIFAR-{n}', model=arch, total=len(y),
                       correct=round(score * len(y)), top1=score,
                       validation=info['val_accuracy'],
                       sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       checkpoint=checkpoint, epoch=info['epoch'], max_epochs=info['max_epochs'])
            print(n, arch, checkpoint, info['epoch'], score, flush=True)
            rows.append(row)
    with open(output, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=int, choices=(10, 100))
    p.add_argument('--model', choices=ARCHS)
    p.add_argument('--checkpoint', choices=CHECKPOINTS, default='best')
    p.add_argument('--output', default='evaluation.csv')
    args = p.parse_args()
    torch.set_num_threads(4)
    evaluate([args.dataset] if args.dataset else (10, 100),
             [args.model] if args.model else ARCHS, args.output, args.checkpoint)

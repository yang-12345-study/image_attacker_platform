"""Read local MNIST archives and use the project's existing CPU backbones."""
import gzip
import hashlib
import os
import struct
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'cifar_models'))
from train_classifiers import models, load_model, batch

DATA = ROOT / 'data' if (ROOT / 'data').is_dir() else ROOT.parent / '04_原始实验工程/data/cache'
CHECKSUMS = {
    'train': ('f68b3c2dcbeaaa9fbdd348bbdeb94873', 'd53e105ee54ea40749a09fcbcd1e9432'),
    't10k': ('9fb629c4189551a2d022fa330f9573f3', 'ec29112dd5afa0611ce80d1b7f02629c'),
}


def read_data(split):
    for suffix, checksum in zip(('images-idx3', 'labels-idx1'), CHECKSUMS[split]):
        path = DATA / f'{split}-{suffix}-ubyte.gz'
        raw = path.read_bytes()
        if hashlib.md5(raw).hexdigest() != checksum:
            raise ValueError(f'Checksum mismatch: {path}')
        buf = gzip.decompress(raw)
        n = 60000 if split == 'train' else 10000
        if suffix.startswith('images'):
            assert struct.unpack('>IIII', buf[:16]) == (2051, n, 28, 28)
            images = torch.from_numpy(np.frombuffer(buf, np.uint8, offset=16).copy()).view(n, 1, 28, 28)
        else:
            assert struct.unpack('>II', buf[:8]) == (2049, n)
            labels = torch.from_numpy(np.frombuffer(buf, np.uint8, offset=8).copy()).long().view(n)
    return images, labels


def split_ids(y):
    rng = np.random.Generator(np.random.PCG64(42))
    groups = [rng.permutation(np.flatnonzero(y.numpy() == i)) for i in range(10)]
    train = torch.from_numpy(np.concatenate([g[500:] for g in groups]))
    val = torch.from_numpy(np.concatenate([g[:500] for g in groups]))
    assert len(train) == 55000 and len(val) == 5000
    return train, val


def prepare(x, augment=False):
    # Preserve digit orientation. The original backbones expect 3 x 32 x 32.
    if augment:
        u, v = torch.randint(0, 7, (2,)).tolist()
        x = F.pad(x, (5,) * 4)[:, :, u:u+32, v:v+32]
    else:
        x = F.pad(x, (2,) * 4)
    return x.expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)


class DigitModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone = model

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (1, 28, 28):
            raise ValueError('Expected N x 1 x 28 x 28')
        return self.backbone(prepare(x))


def load_mnist(path):
    model, info = load_model(path)
    if info.get('dataset') != 'MNIST':
        raise ValueError('Expected MNIST weights')
    return DigitModel(model).eval(), info

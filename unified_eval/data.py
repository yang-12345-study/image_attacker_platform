"""Datasets, cohorts and best checkpoints for MNIST, CIFAR-10 and CIFAR-100."""

from pathlib import Path
import hashlib
import importlib.util
import numpy as np
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'cifar_models'))

import cifar                       # noqa: E402
from evaluate import ARCHS, load   # noqa: E402



def _mnist():
    # Load by path: mnist_models also has an evaluate.py that would shadow the CIFAR one.
    if 'mnist_cpu' not in sys.modules:
        spec = importlib.util.spec_from_file_location('mnist_cpu', ROOT / 'mnist_models' / 'mnist_cpu.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules['mnist_cpu'] = module
        spec.loader.exec_module(module)
    return sys.modules['mnist_cpu']


DATASETS = {'mnist': ('MNIST', 10), 'cifar10': ('CIFAR-10', 10), 'cifar100': ('CIFAR-100', 100)}


def test_set(name):
    """uint8 images [N,C,H,W], int64 labels, class names."""
    if name == 'mnist':
        x, y = _mnist().read_data('t10k')
        return x, y, [str(i) for i in range(10)]
    return cifar.archive(DATASETS[name][1])


def cohort(y, classes, ranks=(4, 8)):
    """Per class PCG64(42) order, zero-based ranks [a, b), class-major. Default 4..7 (ranks 5-8)
    is the published native_best200 cohort; ranks 0..9 is the nested main-report list."""
    # Same generator calls as cifar.stratified, without requiring equal class sizes (MNIST).
    a, b = ranks
    rng = np.random.Generator(np.random.PCG64(42))
    order = [rng.permutation(np.flatnonzero(y.numpy() == c)) for c in range(classes)]
    ids = np.stack([g[a:b] for g in order]).flatten()
    if len(y) == 10000 and classes in (10, 100) and all(len(g) == len(order[0]) for g in order):
        assert np.array_equal(ids, cifar.stratified(y, classes)[:, a:b].flatten())
    return ids


def best_model(name, arch):
    """Return (model in eval mode, info, path). MNIST wraps padding and channel copy."""
    if arch not in ARCHS:
        raise ValueError(arch)
    if name == 'mnist':
        path = ROOT / 'mnist_models' / 'runs' / arch / 'best.pt'
        model, info = _mnist().load_mnist(path)
        if (info['arch'], info['classes'], info['max_epochs']) != (arch, 10, 200):
            raise ValueError(f'Checkpoint metadata mismatch: {path}')
    else:
        model, info, path = load(arch, DATASETS[name][1], 'best')
    model.eval()
    model.requires_grad_(False)
    return model, info, Path(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

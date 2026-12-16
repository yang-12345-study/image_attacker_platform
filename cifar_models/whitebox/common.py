"""Shared decisions, goal margins and distances for A05/A06. Final scoring is redone by the runner."""

import math

import torch


VERSION = '1.0.0'
LINF = ('linf', '1/255', (1, 2, 4, 8, 16))
L2 = ('l2', 'float_0_1', (0.25, 0.5, 1.0, 1.5, 2.0))
L0 = ('l0_pixel', 'pixel', (1, 3, 5, 10, 20))
# algorithm: (norm, unit, five levels). IFGSM is an extra baseline outside the eight-slot plan.
SPECS = {'A01': LINF, 'A02': LINF, 'IFGSM': LINF, 'A03': LINF, 'A04': L2, 'A05': L2, 'A06': L0}
NAMES = {'A01': 'FGSM', 'A02': 'PGD', 'IFGSM': 'I-FGSM', 'A03': 'MI-FGSM', 'A04': 'DeepFool',
         'A05': 'C&W-L2', 'A06': 'SparseFool'}
TOL = 1e-6
# CIFAR RGB 32x32 and MNIST grayscale 28x28. MNIST padding happens inside the model wrapper.
SHAPES = {(3, 32, 32), (1, 28, 28)}


def check_images(x):
    if (not isinstance(x, torch.Tensor) or x.device.type != 'cpu' or x.dtype != torch.float32
            or x.ndim != 4 or tuple(x.shape[1:]) not in SHAPES or not len(x)
            or not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1):
        raise ValueError('Expected finite CPU float32 images in [0,1]: N x 3 x 32 x 32 or N x 1 x 28 x 28')


def check_goal(goal, y, target, classes, threshold):
    if goal not in ('U', 'T', 'R'):
        raise ValueError('goal must be U, T or R')
    if not 0 < threshold <= 1:
        raise ValueError('An enabled rejection threshold in (0, 1] is required')
    if y.min() < 0 or y.max() >= classes:
        raise ValueError('Invalid true label')
    if goal == 'T':
        if target is None or target.shape != y.shape or (target == y).any() \
                or target.min() < 0 or target.max() >= classes:
            raise ValueError('T requires valid targets that differ from y')
    elif target is not None:
        raise ValueError('U/R take no target')


def parameters(schema, overrides):
    overrides = overrides or {}
    if overrides.keys() - schema.keys():
        raise ValueError(f'Unknown parameters: {sorted(overrides.keys() - schema.keys())}')
    out = {}
    for key, (default, low, high) in schema.items():
        value = overrides.get(key, default)
        integer = type(default) is int
        if type(value) not in ((int,) if integer else (int, float)) or not low <= value <= high:
            raise ValueError(f'{key} must be in [{low}, {high}]')
        out[key] = value
    return out


def decide(logits, threshold):
    """Max-softmax rejection: confidence strictly below the threshold becomes -1."""
    probs = logits.detach().softmax(1)
    conf, pred = probs.max(1)
    return pred, conf, pred.masked_fill(conf < threshold, -1)


def achieved(decision, goal, y, target=None):
    if goal == 'U':
        return (decision != -1) & (decision != y)
    if goal == 'T':
        return decision == target
    if goal == 'R':
        return decision == -1
    raise ValueError(goal)


def confidence_margin(logits, k, threshold):
    """z_k - logsumexp(z_j, j != k) - logit(threshold); >= 0 exactly when softmax_k >= threshold.

    Same condition as log p_k >= log threshold, but the gradient does not vanish when p_k is
    close to 1, which matters for R on confidently classified images.
    """
    rows = torch.arange(len(logits))
    others = logits.clone()
    others[rows, k] = -math.inf
    t = min(threshold, 1 - 1e-12)
    return logits[rows, k] - others.logsumexp(1) - (math.log(t) - math.log1p(-t))


def violation(logits, goal, y, target, threshold):
    """Per-image value that is <= 0 once the goal is met (up to ties at the boundary).

    U: wrong top-1 and accepted. T: target is top-1 and accepted. R: max probability below the
    threshold. Acceptance is part of U/T because the system rejects low-confidence outputs.
    """
    rows = torch.arange(len(logits))
    if goal == 'R':
        return confidence_margin(logits, logits.argmax(1), threshold)
    keep = y if goal == 'U' else target
    others = logits.clone()
    others[rows, keep] = -math.inf
    if goal == 'U':
        rival = others.argmax(1)
        return torch.maximum(logits[rows, y] - others.max(1).values,
                             -confidence_margin(logits, rival, threshold))
    return torch.maximum(others.max(1).values - logits[rows, target],
                         -confidence_margin(logits, target, threshold))


def level_success(has_candidate, distance, goal_met, budget):
    """Threshold mode: one candidate per search, judged at a level by its own distance."""
    within = bool(has_candidate) and float(distance) <= budget + TOL
    return within, within and bool(goal_met)


def distances(original, candidate):
    """L-infinity, L2 over all 3072 values, and changed spatial pixels (any channel > 1e-6)."""
    d = (candidate.double() - original.double()).abs()
    return (d.flatten(1).amax(1), d.flatten(1).norm(dim=1), (d.amax(1) > TOL).flatten(1).sum(1))

"""Fixed-budget L-infinity gradient methods: A01 FGSM, A02 PGD, I-FGSM and A03 MI-FGSM.

A01/A02/I-FGSM reproduce A02_CIFAR_local/methods.py, which produced the published
native_best200 and ifgsm_best200 records: same objectives, steps, step sizes and PGD start.
A03 follows the team module on branch feat/zxh-mi-fgsm-deepfool (steps 10, momentum 1.0,
alpha = eps/steps, gradient scaled by its L1 norm per image, R stops once rejected), batched.
Each call handles one budget level; images keep independent state inside the batch.
"""

import torch
from torch.nn import functional as F

from .common import check_goal, check_images, decide, parameters


VERSION = '1.0.0'
PARAMS = {
    'A01': {},
    'A02': {'steps': (10, 1, 100)},
    'IFGSM': {'steps': (10, 1, 100)},
    'A03': {'steps': (10, 1, 100), 'momentum': (1.0, 0.0, 1.0)},
}
BASE = {'A01': 'FGSM', 'A02': 'PGD', 'IFGSM': 'I-FGSM', 'A03': 'MI-FGSM'}


def objective(logits, y, goal, target=None):
    """Per-image value to maximize. R lowers the largest log-probability (MinMaxProb)."""
    if goal == 'U':
        return F.cross_entropy(logits, y, reduction='none')
    if goal == 'T':
        return -F.cross_entropy(logits, target, reduction='none')
    return -logits.log_softmax(1).amax(1)


@torch.enable_grad()
def run(code, model, x, y, goal, eps, threshold, target=None, params=None, seed=42):
    """Return (candidates [N,C,H,W], info). Every candidate stays inside the eps-ball and [0,1]."""
    check_images(x)
    if code not in PARAMS or not 0 <= eps <= 1 or model.training:
        raise ValueError('invalid configuration')
    p = parameters(PARAMS[code], params)
    with torch.no_grad():
        classes = model(x[:1]).shape[1]
    check_goal(goal, y, target, classes, threshold)
    origin = x.detach().clone()
    lower, upper = (origin - eps).clamp_min(0), (origin + eps).clamp_max(1)
    steps = p.get('steps', 1)
    n = len(origin)
    iterations = torch.full((n,), steps, dtype=torch.long)
    stop = ['steps_complete'] * n
    if code == 'A02':
        alpha = 2 * eps / steps
        noise = torch.empty_like(origin).uniform_(-eps, eps, generator=torch.Generator().manual_seed(seed))
        point = (origin + noise).clamp(0, 1)
    elif code == 'A01':
        alpha = eps
        point = origin.clone()
    else:
        alpha = eps / steps
        point = origin.clone()
    velocity = torch.zeros_like(origin)
    active = torch.ones(n, dtype=torch.bool)
    for i in range(steps):
        point = point.detach().requires_grad_(True)
        logits = model(point)
        if code == 'A03' and goal == 'R':
            # The team module returns the current iterate once it is already rejected.
            _, _, d = decide(logits, threshold)
            newly = active & (d == -1)
            for j in newly.nonzero().flatten().tolist():
                iterations[j], stop[j] = i, 'rejected'
            active &= d != -1
        value = objective(logits, y, goal, target).sum()
        grad, = torch.autograd.grad(value, point)
        if not torch.isfinite(grad).all():
            raise FloatingPointError('Non-finite input gradient')
        with torch.no_grad():
            if code == 'A03':
                scale = grad.abs().flatten(1).sum(1)
                zero = active & (scale <= 1e-8)
                for j in zero.nonzero().flatten().tolist():
                    iterations[j], stop[j] = i, 'zero_gradient'
                active &= ~zero
                velocity = torch.where(active[:, None, None, None],
                                       p['momentum'] * velocity
                                       + grad / scale.clamp_min(1e-12)[:, None, None, None],
                                       velocity)
                direction = velocity.sign()
            else:
                direction = grad.sign()
            moved = torch.clamp(point + alpha * direction, min=lower, max=upper)
            point = torch.where(active[:, None, None, None], moved, point.detach())
    variant = BASE[code] + ('-MinMaxProb' if goal == 'R' else '')
    return point.detach(), dict(variant=variant, params=dict(p, alpha=alpha,
                                                            random_start=code == 'A02'),
                                iterations=iterations.tolist(), queries=iterations.tolist(),
                                stop_reason=stop)

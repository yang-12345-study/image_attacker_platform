"""A04 DeepFool (Moosavi-Dezfooli et al., CVPR 2016), L2, one final candidate per search.

Ported from the team module on branch feat/zxh-mi-fgsm-deepfool: max_steps 50, overshoot 0.02,
every competing class for U, and the same T/R extensions (linearize the target gap, or the
confidence boundary). Stop rules follow that module: U stops once top-1 changes, T once the
target is accepted, R once rejected. The runner rescores the final point at five L2 levels.
"""

import math
import time

import torch

from .common import check_goal, check_images, confidence_margin, decide, parameters


VERSION = '1.0.0'
PARAMS = {'max_steps': (50, 1, 100), 'overshoot': (0.02, 0.0, 0.2), 'seconds': (60.0, 0.001, 600.0)}
VARIANTS = {'U': 'DeepFool', 'T': 'DeepFool-T-margin', 'R': 'DeepFool-R-msp'}


def _nearest(model, image, y):
    """All K-1 competitors from one replicated batch; returns the closest linearized boundary."""
    with torch.no_grad():
        k = model(image).shape[1]
    others = [c for c in range(k) if c != y]
    batch = image.detach().expand(len(others), -1, -1, -1).clone().requires_grad_(True)
    z = model(batch)
    rows = torch.arange(len(others))
    gaps = z[rows, torch.tensor(others)] - z[:, y]
    grads, = torch.autograd.grad(gaps.sum(), batch)
    norms = grads.flatten(1).norm(dim=1)
    dist = gaps.detach().abs() / norms.clamp_min(1e-8)
    dist[norms <= 1e-8] = float('inf')
    i = int(dist.argmin())
    return grads[i:i + 1], float(dist[i]), len(others)


@torch.enable_grad()
def run_one(model, x, y, goal, threshold, target=None, params=None):
    check_images(x)
    if len(x) != 1 or model.training:
        raise ValueError('Expected one image and an eval-mode model')
    p = parameters(PARAMS, params)
    start = time.perf_counter()
    deadline = start + p['seconds']
    image = x.detach().clone()
    forward, trace, reason, steps = 0, [], 'max_steps', p['max_steps']
    status = 'ok'
    for i in range(steps + 1):
        if time.perf_counter() >= deadline:
            status, reason, i = 'timeout', 'timeout', max(i - 1, 0)
            break
        point = image.detach().clone().requires_grad_(True)
        z = model(point)
        forward += 1
        top, _, d = (int(v) for v in decide(z, threshold))
        if goal == 'U' and top != y:
            reason = 'top1_changed'
            break
        if goal == 'T' and d == target:
            reason = 'target_accepted'
            break
        if goal == 'R' and d == -1:
            reason = 'rejected'
            break
        if i == steps:
            break
        if goal == 'U':
            vector, dist, used = _nearest(model, image, y)
            forward += used
        else:
            if goal == 'R':
                margin = -confidence_margin(z, torch.tensor([top]), threshold)[0]
            elif top != target:
                margin = z[0, target] - z[0, top]
            else:
                margin = confidence_margin(z, torch.tensor([target]), threshold)[0]
            vector, = torch.autograd.grad(margin, point)
            dist = abs(float(margin.detach())) / max(float(vector.norm()), 1e-8)
        norm = float(vector.norm())
        if not math.isfinite(norm):
            raise FloatingPointError('Non-finite boundary gradient')
        if norm <= 1e-8 or not math.isfinite(dist):
            reason = 'zero_gradient'
            break
        trace.append(dist)
        update = (1 + p['overshoot']) * (dist + 1e-5) * vector / norm
        candidate = (image + update).clamp(0, 1)
        if torch.equal(candidate, image):
            reason = 'stalled'
            break
        image = candidate.detach()
    info = dict(variant=VARIANTS[goal], params=p, iterations=i, queries=forward,
                stop_reason=reason, status=status, boundary_distances=trace,
                elapsed_ms=(time.perf_counter() - start) * 1000)
    return (None if status == 'timeout' else image), info


def run(model, x, y, goal, threshold, target=None, params=None):
    check_images(x)
    with torch.no_grad():
        classes = model(x[:1]).shape[1]
    check_goal(goal, y, target, classes, threshold)
    out, infos = [], []
    for i in range(len(x)):
        c, info = run_one(model, x[i:i + 1], int(y[i]), goal, threshold,
                          None if target is None else int(target[i]), params)
        out.append(c)
        infos.append(info)
    return out, infos

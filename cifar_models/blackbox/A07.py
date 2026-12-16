"""Square Attack, pixel-space L-infinity, score-only CPU interface."""

from bisect import bisect_left
import math

import torch

from .common import LimitReached, Task, matches


VERSION = '1.0.0'
# (default, minimum, maximum)
PARAMS = {'p_init': (0.8, 0.001, 1.0), 'max_steps': (1000, 1, 1000)}


def _signs(task, channels, width):
    return torch.randint(2, (1, channels, 1, width), generator=task.rng).float().mul_(2).sub_(1)


def _patch(task, x, eps, step, steps):
    cuts = (10, 50, 200, 500, 1000, 2000, 4000, 6000, 8000)
    decay = bisect_left(cuts, 10000 * step / steps)
    size = x.shape[-1]
    side = min(size - 1, max(1, round(size * math.sqrt(task.params['p_init'] / 2**decay))))
    i, j = torch.randint(size + 1 - side, (2,), generator=task.rng).tolist()
    region = (..., slice(i, i + side), slice(j, j + side))
    signs = _signs(task, x.shape[1], 1)
    patch = (x[region] + eps * signs).clamp(0, 1)
    if torch.equal(patch, task.best[region]):
        patch = (x[region] - eps * signs).clamp(0, 1)
    proposal = task.best.clone()
    proposal[region] = patch
    return proposal


def _objective(task, scores):
    conf, label = scores.max(0)
    d = -1 if task.threshold is not None and conf < task.threshold else int(label)
    if task.goal == 'R':
        value = -conf
    else:
        index = task.target if task.goal == 'T' else task.y
        others = scores.clone()
        others[index] = -1
        margin = scores[index] - others.max()
        value = margin if task.goal == 'T' else -margin
    return matches(d, task.goal, task.y, task.target), float(value)


@torch.inference_mode()
def run(adapter, x, y, request):
    variant = 'square_linf_reject_msp' if request['goal'] == 'R' else 'square_linf'
    task = Task('A07', adapter, x, y, request, PARAMS, variant)
    if task.goal == 'R' and task.threshold is None:
        return task.result('rejection_disabled', 'unsupported')
    eps = request['budget'] / 255.0
    steps = task.params['max_steps']
    best_value = -math.inf
    try:
        for step in range(steps):
            if step == 0:
                proposal = (x + eps * _signs(task, x.shape[1], x.shape[-1])).clamp(0, 1)
            else:
                proposal = _patch(task, x, eps, step, steps)
            scores = task.query(proposal)[0]
            task.iterations += 1
            hit, value = _objective(task, scores)
            if hit or value > best_value:
                task.best, best_value = proposal, value
            if hit:
                return task.result('goal_reached')
            if not task.remaining:
                return task.result('query_limit')
    except LimitReached as exc:
        return task.result(str(exc))
    return task.result('max_steps')

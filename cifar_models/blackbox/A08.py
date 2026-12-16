"""HopSkipJump with L2 boundary projection and decision-only queries."""

import math

import torch

from .common import LimitReached, Task, check_images, matches


VERSION = '1.0.0'
PARAMS = {
    'init_trials': (64, 1, 1000), 'max_steps': (20, 1, 1000),
    'initial_evals': (32, 2, 256), 'max_evals': (128, 2, 512),
    'binary_steps': (16, 1, 30), 'gamma': (1.0, 0.01, 10.0),
}


def _hit(task, images):
    return matches(task.query(images), task.goal, task.y, task.target)


def _keep(task, x, point):
    if task.best is None or (point - x).norm() < (task.best - x).norm():
        task.best = point.clone()


def _initialize(task, x, starts):
    if starts is not None:
        check_images(starts)
    try:
        for i in range(task.params['init_trials']):
            if starts is not None and i < len(starts):
                point = starts[i:i + 1]
            elif i % 3 == 0:
                point = torch.rand(x.shape, generator=task.rng)
            elif i % 3 == 1:
                point = torch.lerp(x, torch.rand(x.shape, generator=task.rng),
                                   float(torch.rand((), generator=task.rng)))
            else:
                size = (4, 8, 16)[(i // 3) % 3]
                noise = torch.rand(1, x.shape[1], size, size, generator=task.rng)
                point = torch.nn.functional.interpolate(noise, size=x.shape[-1], mode='bilinear')
            if _hit(task, point).item():
                _keep(task, x, point)
                return point
    finally:
        task.init_queries = task.queries
    return None


def _boundary(task, x, point, theta):
    # x is eligible. Keep the upper endpoint on the requested side of the boundary.
    lo, hi = 0.0, 1.0
    upper = point
    for _ in range(task.params['binary_steps']):
        if hi - lo <= theta:
            break
        mid = (lo + hi) / 2
        test = torch.lerp(x, point, mid)
        if _hit(task, test).item():
            hi, upper = mid, test
            _keep(task, x, test)
        else:
            lo = mid
    return upper


def _direction(task, x, point, step, theta):
    params = task.params
    count = min(int(params['initial_evals'] * math.sqrt(step)), params['max_evals'], task.remaining)
    if not count:
        raise LimitReached('query_limit')
    radius = 0.1 if step == 1 else math.sqrt(x.numel()) * theta * float((point - x).norm())
    radius = max(radius, 1e-7)
    u = torch.randn((count, *x.shape[1:]), generator=task.rng)
    u /= u.norm(dim=(1, 2, 3), keepdim=True, p=2).clamp_min(1e-12)
    probes = (point + radius * u).clamp(0, 1)
    hits = _hit(task, probes)
    if hits.any():
        valid = probes[hits]
        nearest = (valid - x).flatten(1).norm(dim=1).argmin().item()
        _keep(task, x, valid[nearest:nearest + 1])
    signs = hits.float() * 2 - 1
    if hits.any() and not hits.all():
        signs -= signs.mean()
    estimate = (signs[:, None, None, None] * ((probes - point) / radius)).mean(0, keepdim=True)
    return estimate / estimate.norm().clamp_min(1e-12)


@torch.inference_mode()
def run(adapter, x, y, request):
    variant = 'hsja_l2_reject_decision' if request['goal'] == 'R' else 'hsja_l2'
    task = Task('A08', adapter, x, y, request, PARAMS, variant)
    if task.goal == 'R' and task.threshold is None:
        return task.result('rejection_disabled', 'unsupported')
    if task.params['initial_evals'] > task.params['max_evals']:
        raise ValueError('initial_evals cannot exceed max_evals')
    theta = task.params['gamma'] / x.numel()**1.5
    try:
        start = _initialize(task, x, request.get('initial_images'))
        if start is None:
            status = 'no_candidate' if task.remaining else 'query_limit'
            return task.result('init_no_matching_decision', status)
        point = _boundary(task, x, start, theta)
        for step in range(1, task.params['max_steps'] + 1):
            if not task.remaining:
                return task.result('query_limit')
            task.iterations = step
            direction = _direction(task, x, point, step, theta)
            length = float((point - x).norm()) / math.sqrt(step)
            while length > 1e-7:
                proposal = (point + length * direction).clamp(0, 1)
                if _hit(task, proposal).item():
                    _keep(task, x, proposal)
                    point = _boundary(task, x, proposal, theta)
                    break
                length *= 0.5
            else:
                return task.result('step_too_small')
    except LimitReached as exc:
        result = task.result(str(exc))
        if task.best is None:
            result['stop_reason'] = f'init_{exc}'
        return result
    return task.result('max_steps' if task.remaining else 'query_limit')

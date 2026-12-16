"""A05: Carlini & Wagner L2 (IEEE S&P 2017), tanh box, Adam and a per-image binary search on c.

One search per image returns the smallest-L2 iterate that met the goal under the rejection
rule. The runner then rescores that single candidate at the five L2 levels (threshold mode).
Images are optimized as one batch; each image keeps its own constant and best candidate.
"""

import time

import torch

from .common import achieved, check_goal, check_images, decide, parameters, violation


VERSION = '1.0.0'
# name: (default, minimum, maximum)
PARAMS = {
    'binary_steps': (5, 1, 20),
    'steps': (100, 1, 1000),
    'lr': (0.01, 1e-4, 1.0),
    'initial_const': (0.1, 1e-4, 1e4),
    'kappa': (0.0, 0.0, 50.0),
}
VARIANTS = {'U': 'CW-L2-accepted-misclass', 'T': 'CW-L2-accepted-target', 'R': 'CW-L2-reject-msp'}


@torch.enable_grad()
def run(model, x, y, goal, threshold, target=None, params=None):
    """Return (candidates, info). candidates[i] is None when no iterate met the goal."""
    check_images(x)
    if model.training:
        raise ValueError('Model must be in eval mode')
    p = parameters(PARAMS, params)
    start = time.perf_counter()
    x0 = x.detach().clone()
    n = len(x0)
    with torch.no_grad():
        classes = model(x0[:1]).shape[1]
    check_goal(goal, y, target, classes, threshold)
    # Map [0,1] to tanh space; the clamp keeps atanh finite at exact 0 and 1.
    w0 = torch.atanh((x0 * 2 - 1).clamp(-1 + 1e-6, 1 - 1e-6))
    lower = torch.zeros(n, dtype=torch.float64)
    upper = torch.full((n,), 1e10, dtype=torch.float64)
    const = torch.full((n,), float(p['initial_const']), dtype=torch.float64)
    best = x0.clone()
    best_l2 = torch.full((n,), float('inf'), dtype=torch.float64)
    found = torch.zeros(n, dtype=torch.bool)
    first_hit = torch.full((n,), -1, dtype=torch.long)
    final_const = const.clone()
    step_index = 0
    for _ in range(p['binary_steps']):
        w = w0.clone().requires_grad_(True)
        opt = torch.optim.Adam([w], lr=p['lr'])
        hit = torch.zeros(n, dtype=torch.bool)
        c = const.float()
        for _ in range(p['steps']):
            adv = (torch.tanh(w) + 1) / 2
            logits = model(adv)
            if not torch.isfinite(logits).all():
                raise FloatingPointError('Non-finite logits')
            l2sq = (adv - x0).pow(2).flatten(1).sum(1)
            loss = l2sq + c * violation(logits, goal, y, target, threshold).clamp_min(-p['kappa'])
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            with torch.no_grad():
                _, _, decision = decide(logits, threshold)
                ok = achieved(decision, goal, y, target)
                l2 = (adv.double() - x0.double()).flatten(1).norm(dim=1)
                better = ok & (l2 < best_l2)
                best[better] = adv.detach()[better]
                best_l2[better] = l2[better]
                first_hit[ok & (first_hit < 0)] = step_index
                hit |= ok
                found |= ok
            opt.step()
            step_index += 1
        final_const = const.clone()
        upper = torch.where(hit, torch.minimum(upper, const), upper)
        lower = torch.where(hit, lower, torch.maximum(lower, const))
        const = torch.where(upper < 1e9, (lower + upper) / 2, const * 10)
    elapsed = time.perf_counter() - start
    candidates = [best[i:i + 1].clone() if found[i] else None for i in range(n)]
    info = dict(variant=VARIANTS[goal], params=p, iterations=step_index, queries=step_index,
                stop_reason=['goal_reached' if f else 'not_reached' for f in found.tolist()],
                first_hit_step=first_hit.tolist(), final_const=final_const.tolist(),
                search_l2=[float(v) if f else None for v, f in zip(best_l2.tolist(), found.tolist())],
                batch_elapsed_ms=elapsed * 1000)
    return candidates, info

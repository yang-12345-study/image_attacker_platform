"""A06: SparseFool (Modas et al., CVPR 2019) with a spatial-pixel linear solver.

Each outer iteration runs DeepFool from the current point, places the boundary point
x_B = x0 + lambda * (x_DF - x0), takes the boundary normal there, and then moves one spatial
pixel at a time (all three channels, largest normal first) until the linearized boundary is
crossed. The original solver selects single channels; counting by pixel matches the team's
l0_pixel budget, so this variant is named SparseFool-pixel.

U is the original goal plus the acceptance rule. T and R are extensions with their own variant
names: the boundary is the target-vs-best-other margin, or the log max-probability threshold.
One search per image; the runner rescores the final candidate at the five pixel levels.
"""

import math
import time

import torch

from .common import achieved, check_goal, check_images, confidence_margin, decide, parameters


VERSION = '1.0.0'
PARAMS = {
    'max_iter': (20, 1, 100),
    'lambda_': (1.0, 1.0, 5.0),
    'overshoot': (0.02, 0.0, 0.2),
    'deepfool_steps': (50, 1, 200),
    'candidates': (10, 2, 100),
    'seconds': (60.0, 0.001, 600.0),
}
VARIANTS = {'U': 'SparseFool-pixel', 'T': 'SparseFool-pixel-T-margin',
            'R': 'SparseFool-pixel-R-msp'}


class _Timeout(Exception):
    pass


class _Search:
    def __init__(self, model, x0, y, goal, target, threshold, p):
        self.model, self.x0, self.y, self.goal = model, x0, y, goal
        self.target, self.threshold, self.p = target, threshold, p
        self.log_t = math.log(threshold)
        self.deadline = time.perf_counter() + p['seconds']
        self.forward = 0
        self.fallbacks = 0

    def tick(self):
        if time.perf_counter() >= self.deadline:
            raise _Timeout

    def status(self, point):
        self.tick()
        with torch.no_grad():
            logits = self.model(point)
        self.forward += 1
        _, _, d = decide(logits, self.threshold)
        y = torch.tensor([self.y])
        t = None if self.target is None else torch.tensor([self.target])
        return bool(achieved(d, self.goal, y, t)), logits[0]

    def margin(self, point, logits, ref=None):
        """Boundary piece g (g >= 0 on the goal side), its gradient at `point`, and g itself.

        The piece is chosen from what is still missing at `ref` (default: `point`), as in
        SparseFool, where the normal at x_B belongs to the boundary that x_i has not crossed.
        U: true class vs. the adversarial class reached at `point` (or the nearest competitor),
        then acceptance once wrong. T: target vs. best other class, then target acceptance.
        R: log max-probability vs. log threshold.
        """
        ref = logits if ref is None else ref
        ref_top = int(ref.argmax())
        top = int(logits.argmax())
        thr, y = self.threshold, self.y

        def accept(z, k):
            return confidence_margin(z[None], torch.tensor([k]), thr)[0]

        if self.goal == 'U':
            if ref_top == y:
                if top == y:
                    return self._nearest(point, logits)
                fn = lambda z: z[top] - z[y]
            else:
                fn = lambda z: accept(z, ref_top)
        elif self.goal == 'T':
            t = self.target
            if ref_top != t:
                def fn(z):
                    others = z.clone()
                    others[t] = -math.inf
                    return z[t] - others.max()
            else:
                fn = lambda z: accept(z, t)
        else:
            fn = lambda z: -accept(z, int(z.argmax()))
        point = point.detach().clone().requires_grad_(True)
        g = fn(self.model(point)[0])
        self.forward += 1
        grad, = torch.autograd.grad(g, point)
        return float(g.detach()), grad[0], fn

    def _nearest(self, point, logits):
        # DeepFool step over the top competing classes; one replicated batch gives all gradients.
        k = min(self.p['candidates'], len(logits)) - 1
        order = logits.argsort(descending=True).tolist()
        cand = [c for c in order if c != self.y][:k]
        batch = point.detach().expand(len(cand), -1, -1, -1).clone().requires_grad_(True)
        z = self.model(batch)
        self.forward += len(cand)
        rows = torch.arange(len(cand))
        gaps = z[rows, torch.tensor(cand)] - z[:, self.y]
        grads, = torch.autograd.grad(gaps.sum(), batch)
        norms = grads.flatten(1).norm(dim=1)
        dist = gaps.detach().abs() / norms.clamp_min(1e-12)
        dist[norms <= 1e-12] = float('inf')
        i = int(dist.argmin())
        k_cls, y = cand[i], self.y
        return float(gaps[i].detach()), grads[i], (lambda z: z[k_cls] - z[y])

    def value(self, fn, point):
        self.tick()
        with torch.no_grad():
            z = self.model(point)[0]
        self.forward += 1
        return float(fn(z))

    def deepfool(self, start):
        point = start.clone()
        for _ in range(self.p['deepfool_steps']):
            ok, logits = self.status(point)
            if ok:
                break
            g, w, _ = self.margin(point, logits)
            norm2 = float(w.pow(2).sum())
            if not math.isfinite(norm2) or norm2 <= 1e-20:
                break
            step = (abs(g) + 1e-5) / norm2 * w
            point = (point + (1 + self.p['overshoot']) * step[None]).clamp(0, 1)
        return point

    def solve(self, xi, normal, offset):
        """Move whole pixels along the normal until offset + normal.(x - xi) > 0."""
        anchor = xi.clone()
        xi = xi.clone()
        height, width = xi.shape[-2:]
        available = torch.ones(height, width, dtype=torch.bool)
        while True:
            self.tick()
            f = offset + float((normal * (xi[0] - anchor[0])).sum())
            if f > 0:
                return xi
            weight = normal.pow(2).sum(0).masked_fill(~available, 0)
            idx = int(weight.flatten().argmax())
            r, c = divmod(idx, width)
            if float(weight[r, c]) <= 1e-20:
                return xi
            need = (-f + 1e-4 * abs(f) + 1e-8) / float(weight[r, c])
            xi[0, :, r, c] = (xi[0, :, r, c] + need * normal[:, r, c]).clamp(0, 1)
            available[r, c] = False


@torch.enable_grad()
def run_one(model, x, y, goal, threshold, target=None, params=None):
    """Search one image [1,3,32,32]. Returns (candidate or None, info)."""
    check_images(x)
    if len(x) != 1 or model.training:
        raise ValueError('Expected one image and an eval-mode model')
    p = parameters(PARAMS, params)
    start = time.perf_counter()
    x0 = x.detach().clone()
    s = _Search(model, x0, int(y), goal, None if target is None else int(target), threshold, p)
    xi = x0.clone()
    candidate, reason, outer = None, 'max_iter', 0
    try:
        ok, _ = s.status(x0)
        if ok:
            raise ValueError('Clean image already meets the goal; it should be ineligible')
        for outer in range(1, p['max_iter'] + 1):
            _, logits_i = s.status(xi)
            x_df = s.deepfool(xi)
            boundary = (x0 + p['lambda_'] * (x_df - x0)).clamp(0, 1)
            _, logits_b = s.status(boundary)
            _, normal, fn = s.margin(boundary, logits_b, ref=logits_i)
            if not torch.isfinite(normal).all() or float(normal.abs().max()) <= 1e-20:
                reason = 'zero_gradient'
                break
            # Original: hyperplane through x_B. When curvature leaves xi on its far side, fall
            # back to the first-order expansion of the same boundary piece at xi.
            offset = float((normal * (xi[0] - boundary[0])).sum())
            if offset >= 0:
                offset = s.value(fn, xi)
                s.fallbacks += 1
            moved = s.solve(xi, normal, offset)
            fool = (x0 + (1 + p['overshoot']) * (moved - x0)).clamp(0, 1)
            ok, _ = s.status(fool)
            if ok:
                candidate, reason = fool, 'goal_reached'
                break
            if torch.equal(moved, xi):
                reason = 'stalled'
                break
            xi = moved
        status = 'ok' if candidate is not None else 'no_candidate'
    except _Timeout:
        status, reason = 'timeout', 'timeout'
    info = dict(variant=VARIANTS[goal], params=p, iterations=outer, queries=s.forward,
                stop_reason=reason, status=status, plane_fallbacks=s.fallbacks,
                elapsed_ms=(time.perf_counter() - start) * 1000)
    return candidate, info


def run(model, x, y, goal, threshold, target=None, params=None):
    """Batch wrapper with the same signature as cw.run; images are searched one by one."""
    check_images(x)
    with torch.no_grad():
        classes = model(x[:1]).shape[1]
    check_goal(goal, y, target, classes, threshold)
    out, infos = [], []
    for i in range(len(x)):
        c, info = run_one(model, x[i:i + 1], y[i], goal, threshold,
                          None if target is None else target[i], params)
        out.append(c)
        infos.append(info)
    return out, infos

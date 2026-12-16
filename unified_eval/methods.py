"""One table of the nine methods and a uniform call that returns per-image candidates.

Fixed-budget methods run once per level. Distance-search methods run once per goal and are
rescored at all five levels (evaluation_mode=threshold). White-box modules see the model;
A07 sees softmax scores only and A08 sees final decisions only, through counting adapters.
"""

from time import perf_counter

import torch

from . import data  # noqa: F401  (puts cifar_models on sys.path)
from whitebox import cw, deepfool, gradient, sparsefool
from whitebox.common import L0, L2, LINF
from blackbox import A07, A08, LabelAdapter, ScoreAdapter

# code: (name, access, (norm, unit, levels), mode)
METHODS = {
    'A01': ('FGSM', 'white-box', LINF, 'fixed'),
    'A02': ('PGD', 'white-box', LINF, 'fixed'),
    'IFGSM': ('I-FGSM', 'white-box', LINF, 'fixed'),
    'A03': ('MI-FGSM', 'white-box', LINF, 'fixed'),
    'A04': ('DeepFool', 'white-box', L2, 'threshold'),
    'A05': ('C&W-L2', 'white-box', L2, 'threshold'),
    'A06': ('SparseFool', 'white-box', L0, 'threshold'),
    'A07': ('Square Attack', 'score black-box', LINF, 'fixed'),
    'A08': ('HopSkipJump', 'label black-box', L2, 'threshold'),
}
ORDER = list(METHODS)


def _blank(n, **common):
    return [dict(common) for _ in range(n)]


def _whitebox_search(code, model, xs, ys, goal, threshold, target, params):
    module = {'A04': deepfool, 'A05': cw, 'A06': sparsefool}[code]
    start = perf_counter()
    cands, info = module.run(model, xs, ys, goal, threshold, target, params)
    batch_ms = (perf_counter() - start) * 1000
    if code == 'A05':
        per = [dict(variant=info['variant'], iterations=info['iterations'], queries=info['queries'],
                    stop_reason=r, status='ok' if c is not None else 'no_candidate',
                    elapsed_ms=batch_ms / len(xs), detail=f'first_hit={h};const={k:.6g}')
               for c, r, h, k in zip(cands, info['stop_reason'], info['first_hit_step'],
                                     info['final_const'])]
        used = info['params']
    else:
        per = []
        for c, i in zip(cands, info):
            if code == 'A06':
                detail = f"plane_fallbacks={i['plane_fallbacks']}"
                status = i['status']
            else:
                detail = 'boundary=' + ';'.join(f'{d:.6g}' for d in i['boundary_distances'])
                status = i['status'] if c is not None else 'timeout'
            per.append(dict(variant=i['variant'], iterations=i['iterations'], queries=i['queries'],
                            stop_reason=i['stop_reason'], status=status,
                            elapsed_ms=i['elapsed_ms'], detail=detail))
        used = info[0]['params']
    return cands, per, used, batch_ms


def _blackbox(code, model, xs, ys, goal, threshold, target, level, sample_ids, classes,
              repeat, run_base, params, seed):
    norm, unit, levels = METHODS[code][2]
    budget = levels[level - 1]

    def scores(batch):
        with torch.inference_mode():
            return model(batch).softmax(1)

    cands, per = [], []
    start_all = perf_counter()
    for j in range(len(xs)):
        count = 0

        def counted(batch):
            nonlocal count
            count += len(batch)
            return scores(batch)

        if code == 'A07':
            module, adapter = A07, ScoreAdapter(counted)
        else:
            module = A08

            def decide_only(batch):
                conf, label = counted(batch).max(1)
                return label.masked_fill(conf < threshold, -1)
            adapter = LabelAdapter(decide_only)
        sid = int(sample_ids[j])
        req = dict(case_id=f'{code}-{goal}-S{level}', sample_id=sid, num_classes=classes, goal=goal,
                   target=None if target is None else int(target[j]),
                   norm=norm, unit='1/255' if code == 'A07' else 'pixel', budget=budget,
                   device='cpu', threshold=threshold, seed=seed, timeout_s=60, max_queries=1000,
                   run_id=f'{run_base}-{sid}-r{repeat}', params=params or {})
        start = perf_counter()
        result = module.run(adapter, xs[j:j + 1], int(ys[j]), req)
        ms = (perf_counter() - start) * 1000
        if count != result['queries']:
            raise RuntimeError('Inconsistent query accounting')
        cands.append(result['candidate'])
        status = result['status']
        if result['candidate'] is None and status == 'ok':
            status = 'no_candidate'
        per.append(dict(variant=result['variant'], iterations=result['iterations'],
                        queries=result['queries'], stop_reason=result['stop_reason'],
                        status=status, elapsed_ms=ms, detail=f"init_queries={result['init_queries']}"))
    used = dict(module.PARAMS and {k: v[0] for k, v in module.PARAMS.items()}, **(params or {}))
    return cands, per, used, (perf_counter() - start_all) * 1000


def search(code, model, xs, ys, goal, threshold, target, level, sample_ids, classes, repeat,
           run_base, params=None, seed=42):
    """Return candidates (list of [1,C,H,W] or None), per-image info, parameters, batch ms."""
    name, access, (norm, unit, levels), mode = METHODS[code]
    if code in ('A07', 'A08'):
        return _blackbox(code, model, xs, ys, goal, threshold, target, level, sample_ids,
                         classes, repeat, run_base, params, seed)
    if mode == 'threshold':
        return _whitebox_search(code, model, xs, ys, goal, threshold, target, params)
    eps = levels[level - 1] / 255
    start = perf_counter()
    adv, info = gradient.run(code, model, xs, ys, goal, eps, threshold, target, params, seed=seed)
    batch_ms = (perf_counter() - start) * 1000
    per = [dict(variant=info['variant'], iterations=it, queries=q, stop_reason=r, status='ok',
                elapsed_ms=batch_ms / len(xs), detail='')
           for it, q, r in zip(info['iterations'], info['queries'], info['stop_reason'])]
    return [adv[j:j + 1] for j in range(len(adv))], per, info['params'], batch_ms

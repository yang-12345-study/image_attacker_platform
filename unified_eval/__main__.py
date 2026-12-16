"""Unified A02 evaluation: python -m unified_eval <dataset> <arch> --methods A01,...,A08 --out DIR.

Same rules for every dataset, model and method: the class-stratified cohort (default ranks 5-8), the
checkpoint's own rejection threshold, eligibility = clean image accepted and correct, goals U/T/R
with T = (y+1) mod K, five levels per norm, two repeats, rescoring by this runner only.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import torch

from .data import ARCHS, DATASETS, ROOT, best_model, cohort, sha256, test_set
from .methods import METHODS, ORDER, search

sys.path.insert(0, str(ROOT / 'cifar_models'))
from whitebox.common import TOL, achieved, decide, distances  # noqa: E402

NO_REJECT = 1e-12
CODE_FILES = ['unified_eval/data.py', 'unified_eval/methods.py', 'unified_eval/__main__.py',
              'cifar_models/whitebox/common.py', 'cifar_models/whitebox/gradient.py',
              'cifar_models/whitebox/deepfool.py', 'cifar_models/whitebox/cw.py',
              'cifar_models/whitebox/sparsefool.py', 'cifar_models/blackbox/common.py',
              'cifar_models/blackbox/A07.py', 'cifar_models/blackbox/A08.py']


def write(path, rows, columns=None):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=columns or list(dict.fromkeys(k for r in rows for k in r)),
                           lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def arrhash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


@torch.inference_mode()
def predict(model, x, threshold):
    logits = model(x)
    if not torch.isfinite(logits).all():
        raise RuntimeError('non-finite logits')
    pred, conf, dec = decide(logits, threshold)
    return pred.numpy(), conf.numpy(), dec.numpy()


def evaluate(model, xs, ys, cands, goal, target, threshold):
    """Public rescoring of whatever the method returned."""
    have = np.array([c is not None for c in cands])
    filled = torch.cat([c if c is not None else xs[j:j + 1] for j, c in enumerate(cands)])
    if not torch.isfinite(filled).all() or filled.min() < 0 or filled.max() > 1:
        raise ValueError('candidate outside [0,1] or non-finite')
    preds, confs, decs = predict(model, filled, threshold)
    linf, l2, l0 = (d.numpy() for d in distances(xs, filled))
    hits = achieved(torch.from_numpy(decs), goal, ys, target).numpy() & have
    arr = filled.numpy().astype(np.float32)
    prints = [arrhash(a) if h else '' for a, h in zip(arr, have)]
    return dict(have=have, preds=preds, confs=confs, decs=decs, linf=linf, l2=l2, l0=l0,
                hits=hits, arr=arr, prints=prints)


def main(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    label, classes = DATASETS[a.dataset]
    model, info, path = best_model(a.dataset, a.arch)
    checkpoint_threshold = float(info['threshold'])
    # Rejection off: max softmax >= 1/K always exceeds this, so every output is accepted and the
    # modules need no special case. Recorded as rejection=off, threshold blank.
    threshold = NO_REJECT if a.no_reject else checkpoint_threshold
    weight_sha = sha256(path)
    data_x, data_y, names = test_set(a.dataset)
    if a.dataset != 'mnist' and list(names) != info['labels']:
        raise ValueError('label order mismatch')
    ids = cohort(data_y, classes, a.ranks)
    x = data_x[ids].float().div_(255)
    y = data_y[ids]
    clean_pred, clean_conf, clean_dec = predict(model, x, threshold)
    eligible = clean_dec == y.numpy()
    selected = np.flatnonzero(eligible)
    if a.shard:
        k, total = (int(v) for v in a.shard.split('/'))
        selected = np.array_split(selected, total)[k - 1]
    if a.limit:
        selected = selected[:a.limit]
    out = Path(a.out).resolve()
    if (out / 'result.json').exists():
        raise FileExistsError(f'{out} is complete; choose a new --out')
    out.mkdir(parents=True, exist_ok=True)
    write(out / 'manifest.csv', [dict(dataset=label, id=int(i), label=int(data_y[i]),
                                      class_name=names[int(data_y[i])]) for i in ids])
    write(out / 'clean.csv', [dict(dataset=label, model=a.arch, sample_id=int(i), y=int(y[j]),
                                   clean_pred=int(clean_pred[j]), clean_conf=float(clean_conf[j]),
                                   clean_decision=int(clean_dec[j]), eligible=bool(eligible[j]))
                              for j, i in enumerate(ids)])
    cfg = dict(dataset=label, model=a.arch, checkpoint='best', epoch=info['epoch'],
               weight_sha256=weight_sha, rejection='off' if a.no_reject else 'on',
               threshold=None if a.no_reject else threshold,
               checkpoint_threshold=checkpoint_threshold, sample_seed=42, sample_ranks=list(a.ranks), method_seed=a.seed,
               sample_source=f'stratified class order, ranks {a.ranks[0] + 1}-{a.ranks[1]}, PCG64 seed 42',
               sample_count=len(ids), eligible_count=int(eligible.sum()),
               evaluated_ids=[int(ids[i]) for i in selected], shard=a.shard or '1/1',
               clean_correct=int((clean_pred == y.numpy()).sum()),
               clean_rejected=int((clean_dec == -1).sum()),
               methods=a.methods, goals=a.goals, params={}, repeats=2, device='cpu',
               torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads(),
               python=sys.version.split()[0], platform=platform.platform(),
               code_sha256={f: sha256(ROOT / f) for f in CODE_FILES})
    xs, ys = x[selected].contiguous(), y[selected]
    sid = ids[selected]
    records, differences, artifacts = [], [], []
    started = perf_counter()
    for code in a.methods:
        name, access, (norm, unit, levels), mode = METHODS[code]
        params = a.params.get(code)
        for goal in a.goals:
            target = (ys + 1) % classes if goal == 'T' else None
            runs = range(1, 6) if mode == 'fixed' else (5,)
            for level in runs:
                outputs = []
                tag = f'{code}-{goal}' + (f'-S{level}' if mode == 'fixed' else '')
                for rep in (1, 2):
                    run_base = f'{a.dataset}-{a.arch}-best-{tag}'
                    cands, per, used, batch_ms = search(code, model, xs.clone(), ys.clone(), goal,
                                                        threshold, target, level, sid, classes,
                                                        rep, run_base, params, a.seed)
                    cfg['params'][code] = used
                    ev = evaluate(model, xs, ys, cands, goal, target, threshold)
                    outputs.append((ev['decs'].tolist(), ev['hits'].tolist(), ev['prints'],
                                    [p['stop_reason'] for p in per], [p['queries'] for p in per]))
                    if rep == 1:
                        np.savez_compressed(out / f'{tag}.npz', ids=sid, original=data_x[sid].numpy(),
                                            candidate=ev['arr'], has_candidate=ev['have'])
                        artifacts.append(dict(case=tag, path=f'{tag}.npz', sha256=sha256(out / f'{tag}.npz'),
                                              count=len(sid)))
                    scored = (level,) if mode == 'fixed' else range(1, 6)
                    for lv in scored:
                        budget = levels[lv - 1]
                        limit = budget / 255 if norm == 'linf' else budget
                        dist = {'linf': ev['linf'], 'l2': ev['l2'], 'l0_pixel': ev['l0']}[norm]
                        for j in range(len(sid)):
                            have = bool(ev['have'][j])
                            within = have and float(dist[j]) <= limit + TOL
                            status = per[j]['status']
                            if mode == 'fixed' and have and not within:
                                status = 'invalid_budget'
                            records.append(dict(
                                dataset=label, model=a.arch, epoch=info['epoch'],
                                weight_sha256=weight_sha, rejection='off' if a.no_reject else 'on',
                                threshold='' if a.no_reject else threshold, method_code=code,
                                method=name, access=access, variant=per[j]['variant'],
                                case_id=f'{code}-{goal}-S{lv}', run_id=f'{run_base}-{int(sid[j])}-r{rep}',
                                repeat_id=rep, goal=goal,
                                target='' if target is None else int(target[j]), norm=norm,
                                level=f'S{lv}', budget=budget, unit=unit, evaluation_mode=mode,
                                seed=a.seed, sample_id=int(sid[j]), y=int(ys[j]),
                                clean_pred=int(clean_pred[selected[j]]),
                                clean_conf=float(clean_conf[selected[j]]),
                                clean_decision=int(clean_dec[selected[j]]), eligible=True,
                                status=status, adv_top1=int(ev['preds'][j]) if have else '',
                                adv_conf=float(ev['confs'][j]) if have else '',
                                adv_decision=int(ev['decs'][j]) if have else '',
                                success=within and bool(ev['hits'][j]),
                                linf=float(ev['linf'][j]) if have else '',
                                l2=float(ev['l2'][j]) if have else '',
                                l0_pixel=int(ev['l0'][j]) if have else '',
                                within_budget=within if have else '',
                                iterations=per[j]['iterations'], queries=per[j]['queries'],
                                stop_reason=per[j]['stop_reason'], detail=per[j]['detail'],
                                elapsed_ms=per[j]['elapsed_ms'] if lv == scored[0] else '',
                                batch_elapsed_ms=batch_ms if lv == scored[0] and j == 0 else '',
                                candidate_sha256=ev['prints'][j], artifact_path=f'{tag}.npz',
                                array_index=j))
                    hits = [r['success'] for r in records[-len(sid) * len(scored):]
                            if r['case_id'].endswith(f'S{scored[-1]}')]
                    print(a.dataset, a.arch, tag, f'r{rep}', 'candidates', int(ev['have'].sum()),
                          '/', len(sid), 'top-level hits', sum(hits), f'{batch_ms / 1000:.1f}s',
                          flush=True)
                for j in range(len(sid)):
                    first = tuple(o[j] for o in outputs[0])
                    if first != tuple(o[j] for o in outputs[1]):
                        differences.append(dict(method=code, goal=goal, case=tag,
                                                sample_id=int(sid[j])))
    write(out / 'records.csv', records)
    write(out / 'artifacts.csv', artifacts)
    write(out / 'differences.csv', differences, ['method', 'goal', 'case', 'sample_id'])
    (out / 'settings.json').write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf8')
    result = dict(**cfg, records=len(records), repeat_mismatches=len(differences),
                  wall_seconds=perf_counter() - started, status='complete')
    (out / 'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf8')
    print(out, 'records', len(records), 'differences', len(differences), flush=True)


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dataset', choices=DATASETS)
    ap.add_argument('arch', choices=ARCHS)
    ap.add_argument('--methods', default=','.join(ORDER))
    ap.add_argument('--goals', default='U,T,R')
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', default='', help='k/K: evaluate the k-th of K equal parts of eligible images')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--params', default='{}', help='JSON keyed by method code')
    ap.add_argument('--ranks', default='4:8', help='zero-based per-class rank range a:b (default 4:8 = ranks 5-8)')
    ap.add_argument('--seed', type=int, default=42, help='method seed (PGD start, A07/A08 randomness)')
    ap.add_argument('--no-reject', action='store_true',
                    help='disable rejection: plain top-1 U/T, eligibility = clean correct; R not applicable')
    a = ap.parse_args(argv)
    a.methods = [m.strip() for m in a.methods.split(',') if m.strip()]
    a.goals = [g.strip() for g in a.goals.split(',') if g.strip()]
    a.params = json.loads(a.params)
    a.ranks = tuple(int(v) for v in a.ranks.split(':'))
    if len(a.ranks) != 2 or not 0 <= a.ranks[0] < a.ranks[1]:
        ap.error('bad --ranks')
    if not a.methods or set(a.methods) - set(METHODS) or not a.goals or set(a.goals) - set('UTR'):
        ap.error('bad --methods or --goals')
    if a.no_reject and 'R' in a.goals:
        if a.goals != ['U', 'T', 'R']:
            ap.error('R is not applicable without rejection')
        a.goals = ['U', 'T']
    if a.shard:
        k, total = (int(v) for v in a.shard.split('/'))
        if not 1 <= k <= total:
            ap.error('bad --shard')
    return a


if __name__ == '__main__':
    main(parse())

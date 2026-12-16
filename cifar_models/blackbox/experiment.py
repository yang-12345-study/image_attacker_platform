"""One CPU evaluation. Keep searches and per-budget decisions separate."""

from time import perf_counter

import torch

from . import A07, A08, LabelAdapter, ScoreAdapter
from .common import SPECS, check_images, matches


def decisions(probs, threshold):
    confidence, label = probs.max(1)
    return label.masked_fill(confidence < threshold, -1)


def predict(probs, threshold):
    return int(probs.argmax(1)), float(probs.max()), int(decisions(probs, threshold))


def request_for(config, algorithm, goal, level, sample_id, y, repeat):
    norm, unit, budgets = SPECS[algorithm]
    n = config['dataset']
    case = f'{algorithm}-{goal}-S{level}'
    return dict(case_id=case, sample_id=sample_id, num_classes=n, goal=goal,
                target=(y + 1) % n if goal == 'T' else None, norm=norm, unit=unit,
                budget=budgets[level-1], device='cpu', threshold=config['threshold'],
                seed=config['seed'], timeout_s=config['timeout_s'], max_queries=config['max_queries'],
                run_id=f"cifar{n}-{config['model']}-{config['checkpoint']}-{case}-{sample_id}-r{repeat}")


def score_level(base, level):
    algorithm = base['algorithm']
    norm, unit, budgets = SPECS[algorithm]
    budget = budgets[level-1]
    limit = budget / 255 if norm == 'linf' else budget
    row = dict(base, case_id=f"{algorithm}-{base['goal']}-S{level}", level=f'S{level}',
               norm=norm, budget=budget, unit=unit, within_budget=None, success=None)
    if not row['eligible']:
        return row
    if row[norm] is not None:
        row['within_budget'] = int(row[norm] <= limit + 1e-6)
        if algorithm == 'A07' and not row['within_budget']:
            raise ValueError('Square Attack exceeded its fixed budget')
    row['success'] = int(bool(row['within_budget']) and
                         matches(row['adv_decision'], row['goal'], row['y'], row['target']))
    return row


def search(scores, x, y, req, algorithm):
    count = 0

    def counted(batch):
        nonlocal count
        count += len(batch)
        if count > req['max_queries']:
            raise RuntimeError('Query limit exceeded')
        return scores(batch)

    if algorithm == 'A07':
        module, adapter = A07, ScoreAdapter(counted)
    else:
        module = A08
        adapter = LabelAdapter(lambda batch: decisions(counted(batch), req['threshold']))
    start = perf_counter()
    result = module.run(adapter, x, y, req)
    result['elapsed_ms'] = (perf_counter() - start) * 1000
    if count != result['queries']:
        raise RuntimeError('Inconsistent query accounting')
    return result


@torch.inference_mode()
def evaluate_image(model, x, y, index, config):
    """Return a clean record, one row per real call, and five decisions per goal."""
    check_images(x, single=True)

    def scores(images):
        logits = model(images)
        if logits.shape != (len(images), config['dataset']) or not torch.isfinite(logits).all():
            raise ValueError('Unexpected classifier output')
        return logits.softmax(1)

    threshold = config['threshold']
    top, confidence, decision = predict(scores(x), threshold)
    clean = dict(sample_id=index, y=y, clean_top1=top, clean_conf=confidence,
                 clean_decision=decision, eligible=int(decision == y))
    calls, records = [], []
    for repeat in (1, 2):
        for algorithm in SPECS:
            for goal in 'UTR':
                # HSJA minimizes the distance once. S1–S5 share the same search ID.
                for level in (range(1, 6) if algorithm == 'A07' else (5,)):
                    req = request_for(config, algorithm, goal, level, index, y, repeat)
                    ident = dict(sample_id=index, repeat_id=repeat, algorithm=algorithm,
                                 goal=goal, target=req['target'])
                    base = dict(clean, **ident, run_id=None, status='ineligible',
                                stop_reason='clean_rejected' if decision == -1 else 'clean_wrong',
                                adv_top1=None, adv_conf=None, adv_decision=None,
                                linf=None, l2=None, l0_pixel=None)
                    if clean['eligible']:
                        result = search(scores, x, y, req, algorithm)
                        proposal = result.pop('candidate')
                        calls.append(dict(ident, **result))
                        for key in ('run_id', 'status', 'stop_reason'):
                            base[key] = result[key]
                        if proposal is not None:
                            check_images(proposal, single=True)
                            delta = (proposal.double() - x.double()).abs()
                            top1, conf, d = predict(scores(proposal), threshold)
                            base.update(adv_top1=top1, adv_conf=conf, adv_decision=d,
                                        linf=float(delta.max()), l2=float(delta.norm()),
                                        l0_pixel=int((delta.amax(1) > 1e-6).sum()))
                    levels = (level,) if algorithm == 'A07' else range(1, 6)
                    records.extend(score_level(base, i) for i in levels)
    return clean, calls, records

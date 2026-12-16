"""Pool every shard: python -m unified_eval.report <results root> [--published <repo root>].

Statistics use repeat 1; repeat 2 is the reproducibility check. Writes, under <root>/summary:
overview.csv (dataset x method x goal, all models and levels), by_level.csv, by_model.csv,
clean.csv, coverage.csv (405 slots), repeats.json and, when --published is given,
published_check.json comparing FGSM/PGD/I-FGSM with cifar_evaluation records.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .methods import METHODS, ORDER

DATASETS = ['MNIST', 'CIFAR-10', 'CIFAR-100']
ARCHS = ['cnn', 'resnet18_narrow', 'vit_conv64']


def read(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def truth(v):
    return v == 'True'


def pool(rows):
    n = len(rows)
    s = sum(truth(r['success']) for r in rows)
    valid = [r for r in rows if r['within_budget'] == 'True']
    out = dict(records=n, successes=s, success_pct=round(100 * s / n, 2) if n else 'N/A',
               accepted_correct=sum(r['adv_decision'] == r['y'] for r in valid),
               accepted_wrong=sum(r['adv_decision'] not in ('-1', r['y']) for r in valid),
               rejected=sum(r['adv_decision'] == '-1' for r in valid),
               over_budget_or_none=n - len(valid))
    goal = rows[0]['goal'] if rows else ''
    # T: Top-1 equals the target, accepted or not (the success count also requires acceptance).
    out['target_top1'] = (sum(r['within_budget'] == 'True' and r['adv_top1'] == r['target']
                              for r in rows) if goal == 'T' else '')
    return out


def timing(rows):
    ms = [float(r['elapsed_ms']) for r in rows if r['elapsed_ms']]
    q = [float(r['queries']) for r in rows if r['elapsed_ms'] and r['queries'] not in ('', 'None')]
    return dict(median_ms=round(float(np.median(ms)), 3) if ms else '',
                p95_ms=round(float(np.percentile(ms, 95)), 3) if ms else '',
                median_queries=float(np.median(q)) if q else '',
                timeouts=sum(r['status'] == 'timeout' for r in rows if r['elapsed_ms']))


def main(root, published=None):
    root = Path(root)
    runs = sorted(p.parent for p in root.rglob('result.json'))
    if not runs:
        raise SystemExit(f'no finished runs under {root}')
    rows, clean, mismatches, jobs = [], {}, [], Counter()
    for run in runs:
        info = json.loads((run / 'result.json').read_text(encoding='utf8'))
        jobs[info['dataset'], info['model'], tuple(info['methods'])] += 1
        mismatches += [dict(r, dataset=info['dataset'], model=info['model'])
                       for r in read(run / 'differences.csv')]
        for r in read(run / 'clean.csv'):
            clean[r['dataset'], r['model'], r['sample_id']] = r
        rows += read(run / 'records.csv')
    first = [r for r in rows if r['repeat_id'] == '1']
    second = {(r['dataset'], r['model'], r['case_id'], r['sample_id']): r
              for r in rows if r['repeat_id'] == '2'}
    keys = ('success', 'adv_decision', 'candidate_sha256', 'stop_reason', 'queries')
    agree = sum(all(r[k] == second[(r['dataset'], r['model'], r['case_id'], r['sample_id'])][k]
                    for k in keys) for r in first)
    out = root / 'summary'
    out.mkdir(exist_ok=True)

    def key_order(k):
        d, m = DATASETS.index(k[0]), ORDER.index(k[1])
        return (d, m, *k[2:])

    groups = defaultdict(list)
    for r in first:
        groups['overview', r['dataset'], r['method_code'], r['goal']].append(r)
        groups['level', r['dataset'], r['method_code'], r['goal'], r['level']].append(r)
        groups['model', r['dataset'], r['method_code'], r['goal'], r['level'], r['model']].append(r)

    def table(kind, fields):
        result = []
        for k in sorted((k[1:] for k in groups if k[0] == kind), key=key_order):
            g = groups[(kind, *k)]
            name, access, (norm, unit, levels), mode = METHODS[k[1]]
            row = dict(zip(fields, k))
            row.update(method=name, access=access, norm=norm, mode=mode)
            if kind != 'overview':
                row['budget'] = levels[int(k[3][1]) - 1]
            row.update(pool(g))
            if kind == 'model':
                ok = [float(r[norm]) for r in g if truth(r['success'])]
                row['median_distance_success'] = round(float(np.median(ok)), 6) if ok else ''
                row.update(timing(g))
            result.append(row)
        return result

    overview = table('overview', ['dataset', 'method_code', 'goal'])
    write(out / 'overview.csv', overview)
    write(out / 'by_level.csv', table('level', ['dataset', 'method_code', 'goal', 'level']))
    write(out / 'by_model.csv', table('model', ['dataset', 'method_code', 'goal', 'level', 'model']))

    elig = defaultdict(Counter)
    for (d, m, _), r in clean.items():
        e = elig[d, m]
        e['images'] += 1
        e['clean_correct'] += r['clean_pred'] == r['y']
        e['clean_rejected'] += r['clean_decision'] == '-1'
        e['eligible'] += r['eligible'] == 'True'
    write(out / 'clean.csv', [dict(dataset=d, model=m, **c) for (d, m), c in
                              sorted(elig.items(), key=lambda kv: (DATASETS.index(kv[0][0]), kv[0][1]))])

    present = {(r['dataset'], r['method_code'], r['goal'], r['level']) for r in first}
    models = defaultdict(set)
    for r in first:
        models[r['dataset'], r['method_code'], r['goal'], r['level']].add(r['model'])
    coverage = [dict(dataset=d, method_code=c, method=METHODS[c][0], goal=g, level=f'S{i}',
                     state='complete' if len(models[d, c, g, f'S{i}']) == 3 else
                     ('partial' if (d, c, g, f'S{i}') in present else 'missing'),
                     models=len(models[d, c, g, f'S{i}']))
                for d in DATASETS for c in ORDER for g in 'UTR' for i in range(1, 6)]
    write(out / 'coverage.csv', coverage)
    repeats = dict(records_repeat1=len(first), records_repeat2=len(second), agreeing_pairs=agree,
                   recorded_mismatches=len(mismatches), runs=len(runs),
                   complete_slots=sum(c['state'] == 'complete' for c in coverage),
                   total_slots=len(coverage))
    (out / 'repeats.json').write_text(json.dumps(repeats, indent=2), encoding='utf8')
    if mismatches:
        write(out / 'mismatches.csv', mismatches)
    if published:
        check_published(first, Path(published), out)
    print(json.dumps(repeats, indent=2))
    for r in overview:
        print(r['dataset'], r['method'], r['goal'], r['records'], r['success_pct'])


def check_published(first, repo, out):
    """Same image, model, case and repeat 1: success, decision and candidate hash."""
    mine = {(r['dataset'], r['model'], r['case_id'], r['sample_id']): r for r in first
            if r['method_code'] in ('A01', 'A02', 'IFGSM')}
    rename = {'A01': 'A01', 'A02': 'A02', 'IFGSM': 'IFGSM'}
    result = {}
    for name in ('native_best200', 'ifgsm_best200'):
        compared = same = same_hash = 0
        diffs = []
        for r in read(repo / 'cifar_evaluation' / name / 'records.csv'):
            if r['repeat_id'] != '1':
                continue
            code, goal, level = r['case_id'].split('-')
            k = (r['dataset'], r['model'], f'{rename[code]}-{goal}-{level}', r['sample_id'])
            m = mine.get(k)
            if m is None:
                continue
            compared += 1
            ok = (m['success'] == r['success'] and m['adv_decision'] == r['adv_decision'])
            same += ok
            same_hash += m['candidate_sha256'] == r['candidate_sha256']
            if not ok and len(diffs) < 50:
                diffs.append(dict(key='|'.join(k), published=r['adv_decision'] + '/' + r['success'],
                                  unified=m['adv_decision'] + '/' + m['success']))
        result[name] = dict(compared=compared, same_decision_and_success=same,
                            same_candidate_sha256=same_hash, examples=diffs)
    (out / 'published_check.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print('published check', {k: {x: v[x] for x in v if x != 'examples'} for k, v in result.items()})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root')
    ap.add_argument('--published', help='repository root containing cifar_evaluation/')
    a = ap.parse_args()
    main(a.root, a.published)

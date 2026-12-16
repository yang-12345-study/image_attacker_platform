"""Aggregate each repetition independently. Calls are never summed over S1–S5."""

import csv
import json
from collections import defaultdict

import numpy as np


def write_csv(path, rows, columns=None):
    with path.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns or list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, calls):
    included = [r for r in rows if r['eligible']]
    trials = [calls[r['run_id']] for r in included]
    hits = [r for r in included if r['success']]
    ms = [t['elapsed_ms'] for t in trials]
    r = rows[0]
    output = {key: r[key] for key in ('case_id', 'repeat_id', 'norm', 'budget', 'unit')}
    valid = [a for a in included if a['within_budget']]
    output.update(total=len(rows), eligible=len(included), successes=len(hits),
                  accepted_correct=sum(a['adv_decision'] == a['y'] for a in valid),
                  accepted_wrong=sum(a['adv_decision'] not in (-1, a['y']) for a in valid),
                  rejected=sum(a['adv_decision'] == -1 for a in valid),
                  over_budget=sum(a['within_budget'] == 0 for a in included),
                  asr=len(hits)/len(included) if included else None,
                  median_distance_success=np.median([a[r['norm']] for a in hits]) if hits else None,
                  median_queries=np.median([t['queries'] for t in trials]) if trials else None,
                  median_ms=np.median(ms) if ms else None, p95_ms=np.percentile(ms, 95) if ms else None,
                  timeouts=sum(t['status'] == 'timeout' for t in trials),
                  no_candidate=sum(a['adv_decision'] is None for a in included))
    return output


def report(root, config):
    groups = defaultdict(list)
    calls, clean, records, differences = {}, [], [], []
    for idx in config['sample_ids']:
        path = root / 'parts' / f'{idx:05}.json'
        original, trials, rows = json.loads(path.read_text(encoding='utf8'))
        clean.append(original)
        first = {}
        if (original['sample_id'] != idx or any(r['sample_id'] != idx for r in rows + trials)
                or len({(r['case_id'], r['repeat_id']) for r in rows}) != 60
                or {r['run_id'] for r in rows if r['eligible']} != {t['run_id'] for t in trials}):
            raise ValueError(f'Inconsistent sample, cases or calls in {path}')
        for trial in trials:
            key = trial['run_id']
            if key in calls:
                raise ValueError(f'Duplicate call: {key}')
            calls[key] = trial
        for row in rows:
            records.append(row)
            case, repeat = row['case_id'], row['repeat_id']
            groups[case, repeat].append(row)
            call = calls[row['run_id']] if row['eligible'] else {}
            fields = {**row, **call}
            for k in ('run_id', 'repeat_id', 'elapsed_ms'):
                fields.pop(k, None)
            if repeat == 1:
                first[case] = fields
            elif fields != first[case]:
                differences.append(dict(sample_id=idx, case_id=case))
    if len(groups) != 60 or any(len(rows) != len(clean) for rows in groups.values()):
        raise ValueError('Incomplete evaluation')
    summary = [summarize(group, calls) for _, group in sorted(groups.items())]
    write_csv(root / 'clean.csv', clean)
    write_csv(root / 'records.csv', records)
    write_csv(root / 'calls.csv', list(calls.values()),
              'sample_id repeat_id algorithm goal target status iterations queries stop_reason '
              'variant run_id init_queries elapsed_ms'.split())
    write_csv(root / 'summary.csv', summary)
    write_csv(root / 'differences.csv', differences, ['sample_id', 'case_id'])
    if differences:
        raise RuntimeError('Repeated results differ. Inspect differences.csv.')
    print(f'{root}: {len(records)} decisions, {len(calls)} searches, 0 differences')

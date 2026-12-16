"""P0-06 ledger and coverage, P0-07 standard export files, analysis charts G02-G13, G15 (candidate
rescoring), G16, G18 and P1-03 tables, from one unified results root.

python m05_analysis.py <results root> <tag>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from common import (ARCH_LABEL, ARCHS, COLOR, D, DATASETS, GOAL_LABEL, LEVELS, MARK, NAME, NORM,
                    NORM_LABEL, ORDER, OUTCOME, TEXT2, flush_assets, plt, save, wilson, write_csv, write_json)

BLUE = LinearSegmentedColormap.from_list('seqblue', ['#f4f8fd', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
SPEC8 = ['A01', 'A02', 'A03', 'A04', 'A05', 'A06', 'A07', 'A08']
BASIC = {(m, 'U') for m in SPEC8} | {(m, 'T') for m in ['A01', 'A02', 'A03', 'A05', 'A07', 'A08']}
OWNER = {'A01': 'B1', 'A04': 'B1', 'A02': 'B2', 'A06': 'B2', 'A03': 'B3', 'A08': 'B3', 'A05': 'B4', 'A07': 'B4',
         'IFGSM': 'B2（额外基线）'}
DS_KEY = {lab: key for key, lab, _ in DATASETS}
K = {lab: k for _, lab, k in DATASETS}
LABS = [d[1] for d in DATASETS]
BATCH = ('A01', 'A02', 'IFGSM', 'A03', 'A05')


def load(root):
    frames = []
    for f in sorted(Path(root).glob('*/*/*/s*of*/records.csv')):
        r = pd.read_csv(f, low_memory=False)
        r['job_id'] = '/'.join(f.parent.parts[-4:])
        frames.append(r)
    df = pd.concat(frames, ignore_index=True)
    df['have'] = df['adv_decision'].notna()
    df['within'] = df['within_budget'].astype(str).str.lower().eq('true')
    df['success'] = df['success'].astype(str).str.lower().eq('true')
    valid = df['have'] & df['within']
    dec = df['adv_decision']
    df['outcome'] = np.select([~valid, dec == -1, dec == df['y']], ['none', 'rejected', 'accepted_correct'],
                              'accepted_wrong')
    df['level_n'] = df['level'].str[1].astype(int)
    df['record_id'] = df['run_id'] + '-' + df['level']
    return df


def failure_reason(r):
    if r.success:
        return '达成'
    if r.outcome == 'none':
        if r.status == 'timeout':
            return '超时无候选'
        if r.status == 'invalid_budget' or (r.have and not r.within):
            return '越界'
        return '无有效候选'
    if r.goal == 'R':
        return '仍被正确接受' if r.outcome == 'accepted_correct' else '误分但未拒识'
    if r.outcome == 'accepted_correct':
        return '仍被正确接受'
    if r.outcome == 'rejected':
        if r.goal == 'T' and r.adv_top1 == r.target:
            return '最高类为目标但被拒识'
        return '被拒识'
    return '误入其他类'


def group_summary(r1, keys):
    rows = []
    for k, g in r1.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        m, s = len(g), int(g.success.sum())
        lo, hi = wilson(s, m)
        ms = pd.to_numeric(g['elapsed_ms'], errors='coerce').dropna()
        q = pd.to_numeric(g['queries'], errors='coerce')
        oc = g.outcome.value_counts()
        rows.append(dict(zip(keys, k), planned=m, eligible_M=m, completed=m, successes=s,
                         ASR=s / m if m else np.nan, wilson_lo=lo, wilson_hi=hi,
                         accepted_correct=int(oc.get('accepted_correct', 0)),
                         accepted_wrong=int(oc.get('accepted_wrong', 0)),
                         rejected=int(oc.get('rejected', 0)), no_valid_candidate=int(oc.get('none', 0)),
                         timeouts=int((g.status == 'timeout').sum()), anomalies=int(g.status.isin(['error']).sum()),
                         missing=0, median_ms=ms.median() if len(ms) else np.nan,
                         p95_ms=ms.quantile(0.95) if len(ms) else np.nan, median_queries=q.median()))
    return pd.DataFrame(rows)


def heat_text(ax, mat, fmt, thresh=0.55, scale=1.0, fs=7.5):
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, '—' if np.isnan(v) else fmt(v), ha='center', va='center', fontsize=fs,
                color='white' if (not np.isnan(v) and v / scale > thresh) else '#191919')


def standard_files(df, r1, results, clean, out4):
    for lab in r1.dataset.unique():
        d = out4 / DS_KEY[lab]
        (d / 'config').mkdir(parents=True, exist_ok=True)
        for f, res in results.items():
            if res['dataset'] == lab:
                job = '/'.join(f.parent.parts[-4:])
                write_json(d / 'config' / (job.replace('/', '_') + '.json'), dict(job_id=job, **res))
        sub = df[df.dataset == lab]
        cols = ['dataset', 'job_id', 'case_id', 'run_id', 'record_id', 'sample_id', 'repeat_id', 'y', 'target', 'model',
                'method_code', 'method', 'variant', 'goal', 'norm', 'level', 'budget', 'unit', 'evaluation_mode', 'seed',
                'threshold', 'clean_pred', 'clean_conf', 'clean_decision', 'adv_top1', 'adv_conf', 'adv_decision', 'linf',
                'l2', 'l0_pixel', 'within_budget', 'success', 'status', 'stop_reason', 'iterations', 'queries',
                'candidate_sha256', 'artifact_path', 'array_index']
        rec = sub[cols].copy()
        rec['image_path'] = sub['job_id'] + '/' + sub['artifact_path'] + '#' + sub['array_index'].astype(str)
        rec.to_csv(d / 'records.csv', index=False, encoding='utf-8-sig')
        runs = sub[sub.elapsed_ms.notna()].copy()
        runs['timing_basis'] = np.where(runs.method_code.isin(BATCH), 'batch_average', 'per_image')
        runs['timeout'] = runs.status.eq('timeout')
        known = ['ok', 'invalid_budget', 'no_candidate', 'query_limit', 'timeout']
        runs['error_code'] = np.where(runs.status.isin(known), '', runs.status)
        runs['log'] = 'logs/' + runs.job_id.str.replace('/', '_') + '.log'
        runs[['dataset', 'job_id', 'run_id', 'sample_id', 'model', 'method_code', 'goal', 'level', 'repeat_id',
              'elapsed_ms', 'timing_basis', 'iterations', 'queries', 'timeout', 'error_code', 'stop_reason',
              'log']].to_csv(d / 'runs.csv', index=False, encoding='utf-8-sig')
        clean[clean.dataset == lab].to_csv(d / 'clean.csv', index=False, encoding='utf-8-sig')


def ledger_and_g02(df, r1, results, out4, out5):
    diffs = sum(r['repeat_mismatches'] for r in results.values())
    key1 = r1.groupby(['dataset', 'method_code', 'goal', 'level'])
    key2 = df.groupby(['dataset', 'method_code', 'goal', 'level']).size()
    rows = []
    for lab in LABS:
        for code in ORDER:
            for goal in 'UTR':
                for lv in range(1, 6):
                    k = (lab, code, goal, f'S{lv}')
                    g = key1.get_group(k) if k in key1.groups else r1.iloc[0:0]
                    n_models = g.model.nunique()
                    status = '已验证' if n_models == 3 and key2.get(k, 0) == 2 * len(g) else ('部分完成' if len(g) else '未跑')
                    m, s = len(g), int(g.success.sum())
                    lo, hi = wilson(s, m)
                    oc = g.outcome.value_counts()
                    rows.append(dict(
                        config_id=f'{lab}-{code}-{goal}-S{lv}', dataset=lab, method_code=code, method=NAME[code],
                        goal=goal, level=f'S{lv}', budget=LEVELS[NORM[code]][lv - 1], norm=NORM[code],
                        tier='额外基线' if code == 'IFGSM' else ('基础' if (code, goal) in BASIC else '扩展'),
                        owner=OWNER[code], variant=';'.join(sorted(g.variant.unique())), status=status,
                        models=n_models, M=m, S=s, ASR=s / m if m else np.nan, wilson_lo=lo, wilson_hi=hi,
                        accepted_correct=int(oc.get('accepted_correct', 0)),
                        accepted_wrong=int(oc.get('accepted_wrong', 0)), rejected=int(oc.get('rejected', 0)),
                        no_valid_candidate=int(oc.get('none', 0)), crosscheck_sum_equals_M=int(oc.sum()) == m,
                        timeouts=int((g.status == 'timeout').sum()), note=''))
    led = pd.DataFrame(rows)
    led.to_csv(out4 / 'P0-06_config_ledger_405.csv', index=False, encoding='utf-8-sig')
    spec = led[led.method_code != 'IFGSM']
    cov = dict(planned=len(spec), verified=int((spec.status == '已验证').sum()),
               basic=int((spec.tier == '基础').sum()), extension=int((spec.tier == '扩展').sum()),
               extra_ifgsm=int((led.method_code == 'IFGSM').sum()), repeat_mismatches=diffs,
               records_r1=len(r1), records_r2=int((df.repeat_id == 2).sum()),
               crosscheck_all_ok=bool(led.crosscheck_sum_equals_M.all()))
    write_json(out4 / 'P0-06_coverage_summary.json', cov)
    for lab in LABS:
        sub = led[led.dataset == lab].set_index(['method_code', 'goal', 'level'])
        mat = np.full((len(ORDER), 15), np.nan)
        for i, code in enumerate(ORDER):
            for j, (goal, lv) in enumerate([(g, l) for g in 'UTR' for l in range(1, 6)]):
                row = sub.loc[(code, goal, f'S{lv}')]
                if row.status == '已验证':
                    mat[i, j] = row.ASR * 100
        fig, ax = plt.subplots(figsize=(10.5, 4.6))
        ax.grid(False)
        ax.imshow(mat, cmap=BLUE, vmin=0, vmax=100, aspect='auto')
        heat_text(ax, mat, lambda v: f'{v:.0f}', scale=100)
        for x in (4.5, 9.5):
            ax.axvline(x, color='white', lw=3)
        ax.set_xticks(range(15), [f'{g}\nS{l}' for g in 'UTR' for l in range(1, 6)], fontsize=7.5)
        ylab = []
        for c in ORDER:
            tiers = '/'.join('基' if (c, g) in BASIC else '扩' for g in 'UTR')
            ylab.append(f'{c} {NAME[c]}（额外）' if c == 'IFGSM' else f'{c} {NAME[c]} [{tiers}]')
        ax.set_yticks(range(len(ORDER)), ylab, fontsize=8)
        fig.colorbar(plt.cm.ScalarMappable(cmap=BLUE, norm=plt.Normalize(0, 100)), ax=ax, fraction=0.025, pad=0.01,
                     label='ASR（%）')
        n_ok = int((led[(led.dataset == lab) & (led.method_code != 'IFGSM')].status == '已验证').sum())
        ax.set_title(f'G02 {lab} 覆盖矩阵：规范 120 项中 {n_ok} 项已验证（两轮一致）；格内为三模型合并 ASR%，'
                     '[基/扩] 依次对应 U/T/R', fontsize=9.5)
        save(fig, out5 / 'G02_覆盖矩阵', f'G02_{lab}_coverage_asr', led[led.dataset == lab].to_dict('records'),
             f'{lab} 方法 × U/T/R × 5 档完成状态与 ASR', 'P0-06_config_ledger_405.csv')
    return cov


def g03(pooled, r1, out5):
    rows = []
    for lab in LABS:
        fig, axes = plt.subplots(3, 3, figsize=(11, 8.2), sharey=True)
        for i, norm in enumerate(['linf', 'l2', 'l0_pixel']):
            for j, goal in enumerate('UTR'):
                ax = axes[i, j]
                for code in [c for c in ORDER if NORM[c] == norm]:
                    p = pooled[(pooled.dataset == lab) & (pooled.method_code == code) & (pooled.goal == goal)].sort_values('level')
                    if p.empty:
                        continue
                    xs = LEVELS[norm]
                    ax.plot(xs, p.ASR * 100, marker=MARK[code], color=COLOR[code], label=NAME[code], ms=5)
                    ax.fill_between(xs, p.wilson_lo * 100, p.wilson_hi * 100, color=COLOR[code], alpha=0.08, lw=0)
                    for r in p.itertuples():
                        rows.append(dict(dataset=lab, norm=norm, goal=goal, method=NAME[code], level=r.level,
                                         budget=xs[int(r.level[1]) - 1], S=r.successes, M=r.eligible_M, ASR=r.ASR,
                                         wilson_lo=r.wilson_lo, wilson_hi=r.wilson_hi))
                ax.set_ylim(-3, 103)
                if norm == 'linf':
                    ax.set_xscale('log', base=2)
                ax.set_xticks(LEVELS[norm], [str(v) for v in LEVELS[norm]])
                ax.minorticks_off()
                if i == 0:
                    ax.set_title(GOAL_LABEL[goal])
                if j == 0:
                    ax.set_ylabel(f'{NORM_LABEL[norm]}\nASR（%）')
                if i == 2:
                    ax.set_xlabel('预算（真实数值）')
                if j == 2:
                    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1))
        mm = r1[r1.dataset == lab].groupby('model').sample_id.nunique().to_dict()
        fig.suptitle(f'G03 {lab} 强度曲线（三模型合并，阴影为 95% Wilson 区间；M = ' +
                     '、'.join(f'{ARCH_LABEL[a]} {mm.get(a, 0)}' for a in ARCHS) + '）', y=1.0)
        fig.tight_layout()
        save(fig, out5 / 'G03_强度曲线', f'G03_{lab}_strength', [r for r in rows if r['dataset'] == lab],
             f'{lab} 各方法五档 ASR', 'summary_pooled_models.csv')


def g04(r1, out5):
    for lab in LABS:
        elig = r1[r1.dataset == lab][['model', 'sample_id']].drop_duplicates()
        for goal in 'UTR':
            fig, axes = plt.subplots(1, 9, figsize=(14, 3.1), sharey=True)
            rows = []
            for ax, code in zip(axes, ORDER):
                g = r1[(r1.dataset == lab) & (r1.method_code == code) & (r1.goal == goal)]
                bars = [('原图', {'accepted_correct': len(elig)})]
                bars += [(f'S{lv}', g[g.level_n == lv].outcome.value_counts().to_dict()) for lv in range(1, 6)]
                for x, (name, cnt) in enumerate(bars):
                    tot = max(1, sum(cnt.values()))
                    bottom = 0
                    for key, lbl, col in OUTCOME:
                        v = cnt.get(key, 0) / tot * 100
                        if v:
                            ax.bar(x, v, bottom=bottom, color=col, width=0.78, edgecolor='white', linewidth=1)
                        bottom += v
                        rows.append(dict(dataset=lab, goal=goal, method=NAME[code], bar=name, outcome=lbl,
                                         count=cnt.get(key, 0), total=tot))
                ax.set_xticks(range(6), [b[0] for b in bars], fontsize=7)
                ax.set_title(NAME[code], fontsize=8.5)
                ax.grid(axis='x', visible=False)
            axes[0].set_ylabel('占合格样本 M 的比例（%）')
            handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in OUTCOME]
            fig.legend(handles, [l for _, l, _ in OUTCOME], ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.08), fontsize=8)
            fig.suptitle(f'G04 {lab} 目标 {GOAL_LABEL[goal]}：各档最终决策构成（首列为原图参考组）', y=1.15)
            save(fig, out5 / 'G04_决策构成', f'G04_{lab}_{goal}_outcomes', rows, f'{lab} {goal} 各档决策构成', 'records.csv')


def g05(summ, r1, out5):
    rows, pairs = [], []
    rng = np.random.default_rng(42)
    for lab in LABS:
        fig, axes = plt.subplots(3, 3, figsize=(11, 7.5), sharex=True)
        for i, goal in enumerate('UTR'):
            for j, norm in enumerate(['linf', 'l2', 'l0_pixel']):
                ax = axes[i, j]
                codes = [c for c in ORDER if NORM[c] == norm]
                for y0, arch in enumerate(ARCHS):
                    for k2, code in enumerate(codes):
                        g = summ[(summ.dataset == lab) & (summ.model == arch) & (summ.method_code == code) &
                                 (summ.goal == goal) & (summ.level == 'S5')]
                        if g.empty:
                            continue
                        r = g.iloc[0]
                        yy = y0 + (k2 - (len(codes) - 1) / 2) * 0.16
                        ax.errorbar(r.ASR * 100, yy, xerr=[[max(0, 100 * (r.ASR - r.wilson_lo))], [max(0, 100 * (r.wilson_hi - r.ASR))]],
                                    fmt=MARK[code], color=COLOR[code], ms=5, elinewidth=1, capsize=0,
                                    label=NAME[code] if y0 == 0 else None)
                        rows.append(dict(dataset=lab, goal=goal, norm=norm, model=arch, method=NAME[code], level='S5',
                                         S=r.successes, M=r.eligible_M, ASR=r.ASR, lo=r.wilson_lo, hi=r.wilson_hi))
                ax.set_yticks(range(3), [ARCH_LABEL[a] for a in ARCHS], fontsize=7.5)
                ax.set_xlim(-3, 103)
                if i == 0:
                    ax.set_title(f'{NORM_LABEL[norm]} S5')
                    ax.legend(fontsize=6.5, loc='lower right')
                if j == 0:
                    ax.set_ylabel(GOAL_LABEL[goal])
                if i == 2:
                    ax.set_xlabel('ASR（%），横线为 95% Wilson 区间')
        fig.suptitle(f'G05 {lab} 同预算（S5）、同模型、同目标、同样本的方法对比；只在同一范数列内比较', y=1.0)
        fig.tight_layout()
        save(fig, out5 / 'G05_算法对比', f'G05_{lab}_methods_S5', [r for r in rows if r['dataset'] == lab],
             f'{lab} S5 各模型方法对比', 'summary.csv')
        for goal in 'UTR':
            for norm in ['linf', 'l2']:
                codes = [c for c in ORDER if NORM[c] == norm]
                g = r1[(r1.dataset == lab) & (r1.goal == goal) & (r1.level == 'S5') & r1.method_code.isin(codes)]
                piv = g.pivot_table(index=['model', 'sample_id', 'y'], columns='method_code', values='success', aggfunc='first')
                for ai, a in enumerate(codes):
                    for b in codes[ai + 1:]:
                        if a not in piv or b not in piv:
                            continue
                        pp = piv[[a, b]].dropna().astype(float)
                        diff = (pp[a] - pp[b]).to_numpy()
                        cls = pp.index.get_level_values('y').to_numpy()
                        groups = [np.flatnonzero(cls == c) for c in np.unique(cls)]
                        boots = [diff[np.concatenate([gg[rng.integers(0, len(gg), len(gg))] for gg in groups])].mean()
                                 for _ in range(1000)]
                        A, B = pp[a] == 1, pp[b] == 1
                        pairs.append(dict(dataset=lab, goal=goal, norm=norm, level='S5', method_a=NAME[a], method_b=NAME[b],
                                          n_pairs=len(pp), asr_a=A.mean(), asr_b=B.mean(), diff_pp=diff.mean() * 100,
                                          ci_lo_pp=np.percentile(boots, 2.5) * 100, ci_hi_pp=np.percentile(boots, 97.5) * 100,
                                          both=int((A & B).sum()), only_a=int((A & ~B).sum()), only_b=int((~A & B).sum()),
                                          neither=int((~A & ~B).sum())))
    write_csv(out5 / 'G05_算法对比' / 'G05_paired_differences_S5.csv', pairs)


def g06(pooled, out5):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2), sharey=True)
    rows = []
    for ax, lab in zip(axes, LABS):
        mat = np.full((len(ORDER), 3), np.nan)
        for i, code in enumerate(ORDER):
            for j, goal in enumerate('UTR'):
                p = pooled[(pooled.dataset == lab) & (pooled.method_code == code) & (pooled.goal == goal) & (pooled.level == 'S5')]
                if len(p):
                    mat[i, j] = p.ASR.iloc[0] * 100
                    rows.append(dict(dataset=lab, method=NAME[code], goal=goal, S=int(p.successes.iloc[0]),
                                     M=int(p.eligible_M.iloc[0]), ASR=p.ASR.iloc[0]))
        ax.grid(False)
        ax.imshow(mat, cmap=BLUE, vmin=0, vmax=100, aspect='auto')
        heat_text(ax, mat, lambda v: f'{v:.0f}', scale=100, fs=8)
        ax.set_xticks(range(3), ['U', 'T', 'R'])
        ax.set_title(lab)
    axes[0].set_yticks(range(len(ORDER)), [f'{c} {NAME[c]}' for c in ORDER])
    fig.colorbar(plt.cm.ScalarMappable(cmap=BLUE, norm=plt.Normalize(0, 100)), ax=axes, fraction=0.02, pad=0.01, label='ASR（%）')
    fig.suptitle('G06 三种目标在最大预算 S5 的达成率（三模型合并；U、T、R 按任务分组，不能相加）', y=1.02)
    save(fig, out5 / 'G06_目标对比', 'G06_goals_S5_heatmap', rows, '三数据集 U/T/R S5 ASR 热力图', 'summary_pooled_models.csv')


def g07(summ, out5):
    base = pd.read_csv(D['01'] / 'G01_baseline.csv')
    for goal in 'UTR':
        fig, axes = plt.subplots(len(ORDER), 3, figsize=(10, 15), sharey=True)
        rows = []
        for i, code in enumerate(ORDER):
            for j, lab in enumerate(LABS):
                ax = axes[i, j]
                for arch, col in zip(ARCHS, ['#257de0', '#f47230', '#00b894']):
                    p = summ[(summ.dataset == lab) & (summ.model == arch) & (summ.method_code == code) &
                             (summ.goal == goal)].sort_values('level')
                    if p.empty:
                        continue
                    ax.plot(range(1, 6), p.ASR * 100, color=col, marker='o', ms=3.5, lw=1.5, label=ARCH_LABEL[arch])
                    rows += [dict(goal=goal, method=NAME[code], dataset=lab, model=arch, level=r.level, S=r.successes,
                                  M=r.eligible_M, ASR=r.ASR) for r in p.itertuples()]
                ax.set_ylim(-5, 105)
                ax.set_xticks(range(1, 6), [f'S{v}' for v in range(1, 6)], fontsize=7)
                if i == 0:
                    b = base[(base.dataset == lab) & (base.scope == 'full_test')]
                    ms = summ[(summ.dataset == lab) & (summ.method_code == code) & (summ.goal == goal) & (summ.level == 'S1')]
                    ax.set_title(f'{lab}\n全测试集准确率 ' + '/'.join(f'{v*100:.0f}' for v in b.accuracy) +
                                 '%；M ' + '/'.join(str(int(v)) for v in ms.eligible_M), fontsize=8)
                if j == 0:
                    ax.set_ylabel(NAME[code], fontsize=8)
        axes[0, 2].legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1))
        fig.suptitle(f'G07 目标 {goal}：同一方法在三套数据上的五档曲线（线 = 模型，顺序 CNN/ResNet/ViT）。'
                     '模型、类别数、通道与输入维度都不同，差异不能只归因于数据集', y=1.0, fontsize=9.5)
        fig.tight_layout()
        save(fig, out5 / 'G07_数据集一致性', f'G07_{goal}_datasets', rows, f'{goal} 三数据集对照', 'summary.csv')


def g08(r1, out5):
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, lab in zip(axes, LABS):
        for code in ORDER:
            g = r1[(r1.dataset == lab) & (r1.method_code == code) & (r1.goal == 'U')]
            if g.empty:
                continue
            src = g[g.level == 'S5'] if NORM[code] == 'linf' else g
            ms = pd.to_numeric(src.elapsed_ms, errors='coerce').dropna()
            s5 = g[g.level == 'S5']
            asr = s5.success.mean()
            ax.scatter(ms.median(), asr * 100, s=40, marker=MARK[code], color=COLOR[code], edgecolor='white',
                       linewidth=1.2, zorder=3)
            ax.annotate(NAME[code], (ms.median(), asr * 100), xytext=(4, 3), textcoords='offset points', fontsize=7, color=TEXT2)
            rows.append(dict(dataset=lab, method=NAME[code], goal='U', level='S5', median_ms=ms.median(),
                             p95_ms=ms.quantile(.95), timeout_rate=(g.status == 'timeout').mean(), n=len(s5), ASR=asr,
                             timing_basis='batch_average' if code in BATCH else 'per_image'))
        ax.set_xscale('log')
        ax.set_title(lab)
        ax.set_xlabel('单图中位耗时（毫秒，对数轴；fixed 方法取 S5）')
    axes[0].set_ylabel('U 目标 S5 ASR（%）')
    fig.suptitle('G08 CPU 成本与成功率（4 线程；批量方法按批均摊，搜索类与黑盒为逐图端到端计时）', y=1.03)
    save(fig, out5 / 'G08_CPU成本', 'G08_cost_vs_asr_U', rows, 'U 目标耗时与 ASR', 'runs.csv')
    t = group_summary(r1, ['dataset', 'method_code', 'goal'])
    write_csv(out5 / 'G08_CPU成本' / 'G08_cost_table_all.csv',
              t[['dataset', 'method_code', 'goal', 'eligible_M', 'median_ms', 'p95_ms', 'timeouts', 'median_queries']].to_dict('records'))


def g09(r1, out5):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharey='row')
    rows = []
    caps = np.arange(0, 1001, 10)
    for j, lab in enumerate(LABS):
        ax = axes[0, j]
        for goal, ls in zip('UTR', ['-', '--', ':']):
            for lv, col in zip([1, 3, 5], ['#84b9f3', '#257de0', '#0e3d7e']):
                g = r1[(r1.dataset == lab) & (r1.method_code == 'A07') & (r1.goal == goal) & (r1.level_n == lv)]
                if g.empty:
                    continue
                q, ok = g.queries.to_numpy(), g.success.to_numpy()
                cum = np.array([(ok & (q <= c)).sum() / len(g) for c in caps])
                ax.plot(caps, cum * 100, ls=ls, color=col, lw=1.4, label=f'{goal} S{lv}')
                rows += [dict(dataset=lab, method='Square Attack', goal=goal, level=f'S{lv}', query_cap=int(c),
                              cum_success=float(v), M=len(g)) for c, v in zip(caps[::10], cum[::10])]
        ax.set_title(f'{lab} Square Attack（分数反馈）')
        ax.set_xlabel('查询上限')
        if j == 0:
            ax.set_ylabel('累计成功比例（%，分母含未成功）')
        ax.legend(fontsize=6.5, ncol=3)
        ax = axes[1, j]
        data, labels = [], []
        for code in ['A07', 'A08']:
            for goal in 'UTR':
                g = r1[(r1.dataset == lab) & (r1.method_code == code) & (r1.goal == goal) &
                       (r1.level == ('S1' if code == 'A08' else 'S5'))]
                if g.empty:
                    continue
                data.append(g.queries.to_numpy())
                labels.append(f"{'SQ' if code == 'A07' else 'HSJ'}-{goal}")
                rows.append(dict(dataset=lab, method=NAME[code], goal=goal, level='S5' if code == 'A07' else 'search',
                                 median_queries=float(np.median(g.queries)), exhausted=float((g.queries >= 1000).mean()), M=len(g)))
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.55, medianprops=dict(color='#191919'),
                        flierprops=dict(marker='.', ms=2, markeredgecolor='#999999'))
        for patch, lb in zip(bp['boxes'], labels):
            patch.set_facecolor(COLOR['A07'] if lb.startswith('SQ') else COLOR['A08'])
            patch.set_edgecolor('white')
        if j == 0:
            ax.set_ylabel('实际查询次数（含初始化）')
        ax.set_title(f'{lab} 查询次数分布（SQ 取 S5；HSJ 为一次搜索）', fontsize=9)
    fig.suptitle('G09 黑盒查询成本：上排为 Square Attack 累计成功曲线（实线 U、虚线 T、点线 R）；'
                 'HopSkipJump 在一次搜索内用完预算、五档共用，无法按上限截断', y=1.01)
    fig.tight_layout()
    save(fig, out5 / 'G09_查询成本', 'G09_queries', rows, '黑盒查询成本', 'runs.csv')


def g10(r1, clean, out5):
    for lab in LABS:
        k = K[lab]
        names = pd.read_csv(D['02'] / f'class_map_{DS_KEY[lab]}.csv')
        ce = clean[clean.dataset == lab]
        cdec = np.where(ce.clean_decision == -1, k, ce.clean_decision).astype(int)
        ccm = np.zeros((k, k + 1), int)
        np.add.at(ccm, (ce.y.to_numpy(), cdec), 1)
        for code, goal, lv in [('A02', 'U', 'S3'), ('A05', 'U', 'S3'), ('A07', 'U', 'S3')]:
            g = r1[(r1.dataset == lab) & (r1.method_code == code) & (r1.goal == goal) & (r1.level == lv)]
            dec = np.where(g.outcome == 'none', g.y, np.where(g.adv_decision == -1, k, g.adv_decision.fillna(0))).astype(int)
            cm = np.zeros((k, k + 1), int)
            np.add.at(cm, (g.y.to_numpy(), dec), 1)
            (out5 / 'G10_混淆矩阵').mkdir(exist_ok=True)
            np.savetxt(out5 / 'G10_混淆矩阵' / f'G10_{lab}_{code}_{goal}_{lv}_confusion_full.csv', cm, fmt='%d', delimiter=',', comments='',
                       header='rows=true class; cols=decision 0..K-1 then rejected; no valid candidate counted as unchanged')
            if k == 100:
                cmap_ = names.set_index('class_id').coarse_id.to_dict()
                ticks = names.drop_duplicates('coarse_id').sort_values('coarse_id').coarse_name.tolist()
                show, cshow = np.zeros((20, 21), int), np.zeros((20, 21), int)
                for t in range(100):
                    for d_ in range(101):
                        col = 20 if d_ == 100 else cmap_[d_]
                        show[cmap_[t], col] += cm[t, d_]
                        cshow[cmap_[t], col] += ccm[t, d_]
            else:
                show, cshow, ticks = cm, ccm, names.class_name.tolist()
            fig, axes = plt.subplots(1, 2, figsize=(14, 6.5) if k == 100 else (10.5, 4.6))
            for ax, mtx, ttl in [(axes[0], cshow, '原图（主报告清单全部样本，三模型合计）'),
                                 (axes[1], show, f'{NAME[code]} {goal} {lv}（合格样本，三模型合计）')]:
                ax.grid(False)
                rowsum = mtx.sum(1, keepdims=True).clip(min=1)
                ax.imshow(mtx / rowsum, cmap=BLUE, vmin=0, vmax=1, aspect='auto')
                if k == 10:
                    for (a_, b_), v in np.ndenumerate(mtx):
                        if v:
                            ax.text(b_, a_, v, ha='center', va='center', fontsize=6.5,
                                    color='white' if v / rowsum[a_, 0] > .55 else '#191919')
                fs = 6 if k == 100 else 7
                ax.set_xticks(range(len(ticks) + 1), list(ticks) + ['拒识'], rotation=90, fontsize=fs)
                ax.set_yticks(range(len(ticks)), [f'{t}（n={int(s)}）' for t, s in zip(ticks, mtx.sum(1))], fontsize=fs)
                ax.set_title(ttl, fontsize=9)
                ax.set_xlabel('最终决策')
            axes[0].set_ylabel('真实类别' + ('（按 20 个粗类汇总，完整 100 类见 CSV）' if k == 100 else ''))
            fig.suptitle(f'G10 {lab} 真实类别 × 最终决策（行归一化色深，格内为计数；末列为拒识）', y=1.01)
            fig.tight_layout()
            save(fig, out5 / 'G10_混淆矩阵', f'G10_{lab}_{code}_{goal}_{lv}', None, f'{lab} {NAME[code]} 混淆矩阵', 'records.csv')


def g11(r1, out5):
    rows = []
    codes = ['A02', 'A05', 'A07', 'A08']
    for lab in LABS:
        k = K[lab]
        names = pd.read_csv(D['02'] / f'class_map_{DS_KEY[lab]}.csv').class_name.tolist()
        if k == 10:
            fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
            for ax, code in zip(axes, codes):
                g = r1[(r1.dataset == lab) & (r1.method_code == code) & (r1.goal == 'T') & (r1.level == 'S5')]
                mat = np.full((10, 10), np.nan)
                txt = {}
                for y_, gg in g.groupby('y'):
                    t = (y_ + 1) % 10
                    mat[y_, t] = gg.success.mean() * 100
                    txt[(y_, t)] = f'{int(gg.success.sum())}/{len(gg)}'
                    rows.append(dict(dataset=lab, method=NAME[code], true=names[y_], target=names[t],
                                     S=int(gg.success.sum()), M=len(gg)))
                ax.grid(False)
                ax.imshow(np.zeros((10, 10)), cmap=ListedColormap(['#efefef']))
                ax.imshow(np.ma.masked_invalid(mat), cmap=BLUE, vmin=0, vmax=100)
                for (a_, b_), s in txt.items():
                    ax.text(b_, a_, s, ha='center', va='center', fontsize=6, color='white' if mat[a_, b_] > 55 else '#191919')
                ax.set_xticks(range(10), names, rotation=90, fontsize=6.5)
                ax.set_yticks(range(10), names, fontsize=6.5)
                ax.set_title(f'{NAME[code]} T S5', fontsize=9)
                ax.set_xlabel('指定目标类')
            axes[0].set_ylabel('真实类别')
            fig.suptitle(f'G11 {lab} 定向成功 S/M：只测了轮转配对 t=(y+1) mod 10（10/90 种），灰色为未测配对', y=1.03)
        else:
            fig, ax = plt.subplots(figsize=(14, 3.6))
            for code in codes:
                g = r1[(r1.dataset == lab) & (r1.method_code == code) & (r1.goal == 'T') & (r1.level == 'S5')]
                per = g.groupby('y').success.agg(['sum', 'count'])
                ax.plot(per.index, per['sum'] / per['count'] * 100, MARK[code], color=COLOR[code], ms=4,
                        label=NAME[code], ls='none')
                rows += [dict(dataset=lab, method=NAME[code], true=names[y_], target=names[(y_ + 1) % 100],
                              S=int(r['sum']), M=int(r['count'])) for y_, r in per.iterrows()]
            ax.set_xlabel('真实类别编号（目标 = 编号 + 1）')
            ax.set_ylabel('该类定向成功比例（%）')
            ax.legend(fontsize=7.5, ncol=4)
            ax.set_title('G11 CIFAR-100 每类定向成功（S5；每类 M 很小，只看计数级差异，不据此排名；已测 100/9,900 种配对）')
        save(fig, out5 / 'G11_定向成功', f'G11_{lab}_targeted', [x for x in rows if x['dataset'] == lab],
             f'{lab} 定向成功', 'records.csv')


def g12(r1, out5):
    rows = []
    for lab in LABS:
        fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
        for j, norm in enumerate(['linf', 'l2', 'l0_pixel']):
            codes = [c for c in ORDER if NORM[c] == norm]
            scale = 255 if norm == 'linf' else 1
            for i, subset in enumerate(['全体有效候选', '成功子集']):
                ax = axes[i, j]
                pos, data, cols = [], [], []
                for lv in range(1, 6):
                    for k2, code in enumerate(codes):
                        g = r1[(r1.dataset == lab) & (r1.method_code == code) & (r1.goal == 'U') & (r1.level_n == lv) & r1.have]
                        comp = float(g.within.mean()) if len(g) else np.nan
                        if i == 1:
                            g = g[g.success]
                        col = 'l2' if norm == 'linf' else norm   # L-inf attacks sit exactly on the budget; show their L2
                        v = pd.to_numeric(g[col], errors='coerce').dropna().to_numpy() * (1 if norm == 'linf' else scale)
                        pos.append(lv + (k2 - (len(codes) - 1) / 2) * 0.16)
                        data.append(v if len(v) else np.array([np.nan]))
                        cols.append(COLOR[code])
                        rows.append(dict(dataset=lab, subset=subset, norm=norm, method=NAME[code], level=f'S{lv}', n=len(v),
                                         median=np.median(v) if len(v) else np.nan,
                                         q1=np.percentile(v, 25) if len(v) else np.nan,
                                         q3=np.percentile(v, 75) if len(v) else np.nan, compliance_rate=comp))
                bp = ax.boxplot(data, positions=pos, widths=0.13, patch_artist=True, showfliers=False,
                                medianprops=dict(color='#191919', lw=1))
                for p_, c_ in zip(bp['boxes'], cols):
                    p_.set_facecolor(c_)
                    p_.set_edgecolor(c_)
                if norm != 'linf':
                    ax.plot(range(1, 6), LEVELS[norm], '_', color='#191919', ms=14, mew=1.5)
                ax.set_xticks(range(1, 6), [f'S{v}' for v in range(1, 6)])
                ax.set_title(f'L∞ 方法的实际 L2（其 L∞ 恰等于预算），{subset}' if norm == 'linf'
                             else f'{NORM_LABEL[norm]}，{subset}', fontsize=9)
                if i == 0:
                    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[c]) for c in codes]
                    ax.legend(handles, [NAME[c] for c in codes], fontsize=6.5, loc='upper left')
        fig.suptitle(f'G12 {lab} 目标 U 的实际改动量（箱线为四分位，黑色短线为该档预算；搜索类方法五档共用一个候选；合规率见 CSV）', y=1.0)
        fig.tight_layout()
        save(fig, out5 / 'G12_实际改动', f'G12_{lab}_U_distortion', [x for x in rows if x['dataset'] == lab],
             f'{lab} 实际改动量', 'records.csv')
    cross = r1[r1.have & (r1.level == 'S5')].groupby(['dataset', 'method_code', 'goal'])[['linf', 'l2', 'l0_pixel']].median().reset_index()
    cross['linf_x255'] = cross.linf * 255
    cross.to_csv(out5 / 'G12_实际改动' / 'G12_cross_norm_medians_S5.csv', index=False, encoding='utf-8-sig')


def g13(r1, clean, out5):
    reasons = ['达成', '仍被正确接受', '误入其他类', '误分但未拒识', '被拒识', '最高类为目标但被拒识', '越界', '超时无候选', '无有效候选']
    rcol = dict(zip(reasons, ['#008a17', '#257de0', '#f47230', '#f2a600', '#6a4ce2', '#ee7fac', '#ec4647', '#4a4a4a', '#b8b8b8']))
    rows = []
    for lab in LABS:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
        ce = clean[clean.dataset == lab]
        inel = (f"原图不合格单列：分错 {int((ce.clean_pred != ce.y).sum())}、拒识 {int((ce.clean_decision == -1).sum())}"
                f"（{len(ce)} 张·模型）")
        for ax, goal in zip(axes, 'UTR'):
            for i, code in enumerate(ORDER):
                g = r1[(r1.dataset == lab) & (r1.method_code == code) & (r1.goal == goal) & (r1.level == 'S5')]
                cnt = g.reason.value_counts()
                left = 0
                for rs in reasons:
                    v = cnt.get(rs, 0) / max(1, len(g)) * 100
                    if v:
                        ax.barh(i, v, left=left, color=rcol[rs], height=0.72, edgecolor='white', linewidth=1)
                    left += v
                    rows.append(dict(dataset=lab, goal=goal, method=NAME[code], level='S5', reason=rs,
                                     count=int(cnt.get(rs, 0)), M=len(g)))
            ax.set_yticks(range(len(ORDER)), [NAME[c] for c in ORDER])
            ax.invert_yaxis()
            ax.set_title(GOAL_LABEL[goal])
            ax.set_xlabel('占合格样本 M（%）')
            ax.grid(axis='y', visible=False)
        handles = [plt.Rectangle((0, 0), 1, 1, color=rcol[r]) for r in reasons]
        fig.legend(handles, reasons, ncol=9, loc='upper center', bbox_to_anchor=(0.5, 1.07), fontsize=7.5)
        fig.suptitle(f'G13 {lab} S5 互斥结果原因（{inel}）', y=1.13, fontsize=9.5)
        save(fig, out5 / 'G13_失败原因', f'G13_{lab}_reasons_S5', [x for x in rows if x['dataset'] == lab],
             f'{lab} 失败原因', 'records.csv')


def g15(r1, out5):
    rows = []
    grid = np.round(np.linspace(0.05, 1.0, 96), 4)
    for lab in LABS:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
        for ax, (code, lv) in zip(axes, [('A02', 'S3'), ('A05', 'S3'), ('A07', 'S3')]):
            g = r1[(r1.dataset == lab) & (r1.method_code == code) & (r1.goal == 'U') & (r1.level == lv) & r1.have & r1.within]
            conf, top, y = g.adv_conf.to_numpy(float), g.adv_top1.to_numpy(float), g.y.to_numpy()
            ca = np.array([((conf >= t) & (top == y)).mean() for t in grid])
            wa = np.array([((conf >= t) & (top != y)).mean() for t in grid])
            rj = np.array([(conf < t).mean() for t in grid])
            ax.plot(grid, ca * 100, color='#257de0', label='接受且正确')
            ax.plot(grid, wa * 100, color='#f47230', label='接受但错分（U 成功）')
            ax.plot(grid, rj * 100, color='#6a4ce2', label='拒识')
            for t in g.threshold.astype(float).unique():
                ax.axvline(t, color='#191919', lw=0.8, ls=':')
            ax.set_title(f'{NAME[code]} U {lv}（候选固定，只重判；n={len(g)}）', fontsize=8.5)
            ax.set_xlabel('重判阈值 τ′')
            rows += [dict(dataset=lab, method=NAME[code], level=lv, threshold=t, correct_accepted=a1, wrong_accepted=a2,
                          rejected=a3, n=len(g)) for t, a1, a2, a3 in zip(grid, ca, wa, rj)]
        axes[0].set_ylabel('占已生成候选（%）')
        axes[0].legend(fontsize=7)
        fig.suptitle(f'G15 {lab} 拒识代价（第 2 部分）：同一批候选在不同阈值下重判；点线为三个模型冻结的 τ。'
                     '这不是重新运行', y=1.04)
        save(fig, out5 / 'G15_阈值敏感性', f'G15_{lab}_candidate_rescoring', [x for x in rows if x['dataset'] == lab],
             f'{lab} 候选重判', 'records.csv')


def g16(df, out5):
    keys = ['job_id', 'case_id', 'sample_id', 'model', 'dataset', 'method_code', 'goal', 'level']
    m = df[df.repeat_id == 1].merge(df[df.repeat_id == 2], on=keys, suffixes=('_1', '_2'))
    rows = []
    for (lab, code), g in m.groupby(['dataset', 'method_code']):
        ratio = (pd.to_numeric(g.elapsed_ms_2, errors='coerce') / pd.to_numeric(g.elapsed_ms_1, errors='coerce')).dropna()
        rows.append(dict(dataset=lab, method=NAME[code], pairs=len(g),
                         same_decision=float((g.adv_decision_1.fillna(-9) == g.adv_decision_2.fillna(-9)).mean()),
                         same_success=float((g.success_1 == g.success_2).mean()),
                         same_candidate_hash=float((g.candidate_sha256_1.fillna('') == g.candidate_sha256_2.fillna('')).mean()),
                         max_abs_l2_diff=float((pd.to_numeric(g.l2_1, errors='coerce') - pd.to_numeric(g.l2_2, errors='coerce')).abs().max()),
                         same_queries=float((g.queries_1 == g.queries_2).mean()),
                         time_ratio_median=float(ratio.median()) if len(ratio) else np.nan,
                         time_ratio_p05=float(ratio.quantile(.05)) if len(ratio) else np.nan,
                         time_ratio_p95=float(ratio.quantile(.95)) if len(ratio) else np.nan))
    (out5 / 'G16_重复性').mkdir(exist_ok=True)
    write_csv(out5 / 'G16_重复性' / 'G16_repeat_pairs.csv', rows)


def g18(r1, out5):
    combos = [('A02', 'A03'), ('A02', 'A07'), ('A02', 'IFGSM'), ('A04', 'A05'), ('A05', 'A08'), ('A04', 'A08')]
    rows = []
    for lab in LABS:
        fig, axes = plt.subplots(2, 3, figsize=(10, 6))
        for ax, (x_, y_) in zip(axes.flat, combos):
            g = r1[(r1.dataset == lab) & (r1.goal == 'U') & (r1.level == 'S5') & r1.method_code.isin([x_, y_])]
            piv = g.pivot_table(index=['model', 'sample_id'], columns='method_code', values='success', aggfunc='first').dropna()
            A, B = piv[x_].astype(bool), piv[y_].astype(bool)
            tab = np.array([[int((A & B).sum()), int((A & ~B).sum())], [int((~A & B).sum()), int((~A & ~B).sum())]])
            ax.grid(False)
            ax.imshow(tab / max(1, tab.sum()), cmap=BLUE, vmin=0, vmax=1)
            for (i, j), v in np.ndenumerate(tab):
                ax.text(j, i, v, ha='center', va='center', fontsize=10, color='white' if v / max(1, tab.sum()) > .55 else '#191919')
            ax.set_xticks([0, 1], [f'{NAME[y_]} 成功', f'{NAME[y_]} 失败'], fontsize=7.5)
            ax.set_yticks([0, 1], [f'{NAME[x_]} 成功', f'{NAME[x_]} 失败'], fontsize=7.5)
            ax.set_title(f'按样本取并集 {int((A | B).sum())}/{len(piv)}', fontsize=8.5)
            rows.append(dict(dataset=lab, goal='U', level='S5', method_a=NAME[x_], method_b=NAME[y_], both=tab[0, 0],
                             only_a=tab[0, 1], only_b=tab[1, 0], neither=tab[1, 1], union=int((A | B).sum()), n=len(piv),
                             same_norm=NORM[x_] == NORM[y_]))
        fig.suptitle(f'G18 {lab} 方法互补四格表（U，S5，同一合格样本；跨范数组合只说明覆盖了不同样本，不比较强弱）', y=1.0)
        fig.tight_layout()
        save(fig, out5 / 'G18_方法互补', f'G18_{lab}_overlap', [x for x in rows if x['dataset'] == lab], f'{lab} 方法互补', 'records.csv')


def p103(df, r1, out5):
    pc = r1[r1.level == 'S5'].groupby(['dataset', 'method_code', 'goal', 'y']).success.agg(['sum', 'count']).reset_index()
    pc.columns = ['dataset', 'method_code', 'goal', 'class_id', 'S', 'M']
    pc['ASR'] = pc.S / pc.M
    pc.to_csv(out5 / 'P1-03_per_class_S5.csv', index=False, encoding='utf-8-sig')
    for lab in ['MNIST', 'CIFAR-10']:
        names = pd.read_csv(D['02'] / f'class_map_{DS_KEY[lab]}.csv').class_name.tolist()
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
        for ax, goal in zip(axes, 'UTR'):
            sub = pc[(pc.dataset == lab) & (pc.goal == goal)]
            mat = sub.pivot(index='class_id', columns='method_code', values='ASR').reindex(columns=ORDER).to_numpy() * 100
            cnt = sub.pivot(index='class_id', columns='method_code', values='S').reindex(columns=ORDER).to_numpy()
            mm = sub.pivot(index='class_id', columns='method_code', values='M').reindex(columns=ORDER)
            ax.grid(False)
            ax.imshow(mat, cmap=BLUE, vmin=0, vmax=100, aspect='auto')
            for (i, j), v in np.ndenumerate(cnt):
                if not np.isnan(v):
                    ax.text(j, i, f'{int(v)}', ha='center', va='center', fontsize=6, color='white' if mat[i, j] > 55 else '#191919')
            ax.set_xticks(range(len(ORDER)), [NAME[c] for c in ORDER], rotation=60, fontsize=6.5, ha='right')
            ax.set_yticks(range(10), [f'{names[i]}（M={int(mm.iloc[i].max())}）' for i in range(10)], fontsize=7)
            ax.set_title(f'{GOAL_LABEL[goal]} S5', fontsize=9)
        fig.suptitle(f'P1-03 {lab} 逐类达成数（格内为成功数 S，色深为 S/M；每类 M 很小，不据此排名）', y=1.02)
        save(fig, out5, f'P1-03_{lab}_per_class', None, f'{lab} 逐类热力图', 'P1-03_per_class_S5.csv')
    df.groupby(['dataset', 'method_code', 'goal', 'status']).size().reset_index(name='records').to_csv(
        out5 / 'P1-03_anomaly_audit_status.csv', index=False, encoding='utf-8-sig')
    r1.groupby(['dataset', 'method_code', 'goal', 'stop_reason']).size().reset_index(name='records').to_csv(
        out5 / 'P1-03_stop_reasons.csv', index=False, encoding='utf-8-sig')


def main(root, tag):
    root = Path(root)
    df = load(root)
    r1 = df[df.repeat_id == 1].copy()
    r1['reason'] = [failure_reason(r) for r in r1.itertuples()]
    out5, out4 = D['05'] / tag, D['04'] / tag
    for p in (out5, out4):
        p.mkdir(parents=True, exist_ok=True)
    results = {f: json.loads(f.read_text(encoding='utf8')) for f in root.glob('*/*/*/s*of*/result.json')}
    clean = pd.concat([pd.read_csv(f.parent / 'clean.csv') for f in results], ignore_index=True)
    clean = clean.drop_duplicates(['dataset', 'model', 'sample_id'])
    standard_files(df, r1, results, clean, out4)
    summ = group_summary(r1, ['dataset', 'model', 'method_code', 'goal', 'level'])
    summ['method'] = summ.method_code.map(NAME)
    summ.to_csv(out4 / 'summary.csv', index=False, encoding='utf-8-sig')
    pooled = group_summary(r1, ['dataset', 'method_code', 'goal', 'level'])
    pooled['method'] = pooled.method_code.map(NAME)
    pooled.to_csv(out4 / 'summary_pooled_models.csv', index=False, encoding='utf-8-sig')
    cov = ledger_and_g02(df, r1, results, out4, out5)
    for step in (lambda: g03(pooled, r1, out5), lambda: g04(r1, out5), lambda: g05(summ, r1, out5),
                 lambda: g06(pooled, out5), lambda: g07(summ, out5), lambda: g08(r1, out5), lambda: g09(r1, out5),
                 lambda: g10(r1, clean, out5), lambda: g11(r1, out5), lambda: g12(r1, out5), lambda: g13(r1, clean, out5),
                 lambda: g15(r1, out5), lambda: g16(df, out5), lambda: g18(r1, out5), lambda: p103(df, r1, out5)):
        step()
    write_json(out5 / 'run_overview.json', dict(root=str(root), tag=tag, jobs=len(results), **cov))
    flush_assets(f'm05_{tag}')
    print(json.dumps(cov, ensure_ascii=False))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

"""G14 random-noise control and G19 iteration / momentum / C&W-step ablations (local CPU, main100 list).

python m04_noise_ablation.py <tag of analysis summary to overlay, e.g. main100>
"""
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from common import (ARCH_LABEL, ARCHS, COLOR, D, DATASETS, LEVELS, NAME, NORM_LABEL, flush_assets, plt, save,
                    wilson, write_csv)
from unified_eval import data as U
from whitebox import cw, gradient
from whitebox.common import TOL, achieved, decide, distances

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)


def eligible(key, arch):
    x, y, _ = U.test_set(key)
    k = dict((a, c) for a, _, c in DATASETS)[key]
    ids = U.cohort(y, k, (0, 10))
    model, info, _ = U.best_model(key, arch)
    xs, ys = x[ids].float().div(255), y[ids]
    with torch.inference_mode():
        _, _, dec = decide(model(xs), info['threshold'])
    keep = dec == ys
    return model, float(info['threshold']), xs[keep].contiguous(), ys[keep], torch.as_tensor(ids)[keep], k


@torch.inference_mode()
def outcome(model, thr, x, y, cand, k):
    _, _, dec = decide(model(cand), thr)
    t = (y + 1) % k
    return dict(accepted_correct=int((dec == y).sum()), accepted_wrong=int(((dec >= 0) & (dec != y)).sum()),
                rejected=int((dec == -1).sum()), U=int(achieved(dec, 'U', y).sum()), T=int(achieved(dec, 'T', y, t).sum()),
                R=int(achieved(dec, 'R', y).sum()), M=len(y))


def noise(x, kind, budget, gen):
    n, c, h, w = x.shape
    if kind == 'uniform_linf':
        e = budget / 255
        return (x + torch.empty_like(x).uniform_(-e, e, generator=gen)).clamp(0, 1)
    if kind == 'sign_linf':
        e = budget / 255
        return (x + e * (torch.randint(0, 2, x.shape, generator=gen).float() * 2 - 1)).clamp(0, 1)
    if kind == 'gauss_l2':
        d = torch.randn(x.shape, generator=gen)
        d = d / d.flatten(1).norm(dim=1)[:, None, None, None]
        return (x + budget * d).clamp(0, 1)
    if kind == 'random_pixels_l0':
        out = x.clone()
        for i in range(n):
            pos = torch.randperm(h * w, generator=gen)[:int(budget)]
            vals = torch.rand((c, len(pos)), generator=gen)
            flat = out[i].view(c, -1)
            flat[:, pos] = vals
        return out
    raise ValueError(kind)


KINDS = [('uniform_linf', 'linf', '均匀噪声 U[−ε,ε]'), ('sign_linf', 'linf', '随机符号 ±ε'),
         ('gauss_l2', 'l2', '高斯方向，L2=预算'), ('random_pixels_l0', 'l0_pixel', '随机像素置随机值')]


def g14(tag, replot=False):
    rows = []
    for key, lab, _ in ([] if replot else DATASETS):
        for arch in ARCHS:
            model, thr, xs, ys, ids, k = eligible(key, arch)
            for kind, norm, _ in KINDS:
                for lv, b in enumerate(LEVELS[norm], 1):
                    for seed in (0, 1, 2):
                        gen = torch.Generator().manual_seed(1000 * seed + lv)
                        cand = noise(xs, kind, b, gen)
                        linf, l2, l0 = distances(xs, cand)
                        o = outcome(model, thr, xs, ys, cand, k)
                        rows.append(dict(dataset=lab, model=arch, kind=kind, norm=norm, level=f'S{lv}', budget=b, seed=seed,
                                         median_linf_x255=float(linf.median() * 255), median_l2=float(l2.median()),
                                         median_l0=float(l0.float().median()), **o))
        print('noise', lab, flush=True)
    out = D['05'] / tag / 'G14_噪声对照'
    out.mkdir(parents=True, exist_ok=True)
    if replot:
        df = pd.read_csv(out / 'G14_noise_raw.csv')
    else:
        df = pd.DataFrame(rows)
        df.to_csv(out / 'G14_noise_raw.csv', index=False, encoding='utf-8-sig')
    pooled = df.groupby(['dataset', 'kind', 'norm', 'level', 'budget', 'seed'])[['U', 'T', 'R', 'M']].sum().reset_index()
    agg = pooled.groupby(['dataset', 'kind', 'norm', 'level', 'budget']).agg(
        U=('U', 'mean'), U_min=('U', 'min'), U_max=('U', 'max'), R=('R', 'mean'), R_min=('R', 'min'), R_max=('R', 'max'),
        T=('T', 'mean'), M=('M', 'first')).reset_index()
    for g in 'UTR':
        agg[f'{g}_rate'] = agg[g] / agg.M
    agg.to_csv(out / 'G14_noise_summary.csv', index=False, encoding='utf-8-sig')
    try:
        att = pd.read_csv(D['04'] / tag / 'summary_pooled_models.csv')
    except FileNotFoundError:
        att = None
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharey=True)
    plotted = []
    compare = {'linf': ['A01', 'A02', 'A07'], 'l2': ['A04', 'A05', 'A08'], 'l0_pixel': ['A06']}
    for j, (key, lab, _) in enumerate(DATASETS):
        for i, goal in enumerate('UR'):
            ax = axes[i, j]
            for norm, xs_off in [('linf', 0), ('l2', 1), ('l0_pixel', 2)]:
                pass
            # one panel per goal, budget index on x so the three norms can share an axis
            for kind, norm, label in KINDS:
                a = agg[(agg.dataset == lab) & (agg.kind == kind)].sort_values('level')
                ls = {'linf': '--', 'l2': '-.', 'l0_pixel': ':'}[norm]
                ax.plot(range(1, 6), a[f'{goal}_rate'] * 100, ls=ls, color='#8a8a8a', lw=1.4,
                        marker={'uniform_linf': 'o', 'sign_linf': 's', 'gauss_l2': '^', 'random_pixels_l0': 'D'}[kind],
                        ms=4, label=f'噪声：{label}')
                plotted += a.assign(goal=goal, series=label).to_dict('records')
            if att is not None:
                for norm, codes in compare.items():
                    for code in codes:
                        p = att[(att.dataset == lab) & (att.method_code == code) & (att.goal == goal)].sort_values('level')
                        if len(p):
                            ax.plot(range(1, 6), p.ASR * 100, color=COLOR[code], lw=1.6, label=NAME[code])
            ax.set_xticks(range(1, 6), [f'S{v}' for v in range(1, 6)])
            ax.set_ylim(-3, 103)
            if i == 0:
                ax.set_title(lab)
            if j == 0:
                ax.set_ylabel(f'{goal} 达成率（%）')
    axes[0, 2].legend(fontsize=6.5, loc='upper left', bbox_to_anchor=(1.01, 1))
    fig.suptitle('G14 随机噪声对照（灰色虚线，3 个种子均值）与算法结果（彩色实线），同一合格样本、同一预算档；'
                 '噪声不计入八算法', y=1.01)
    fig.tight_layout()
    save(fig, out, 'G14_noise_vs_attacks', plotted, '随机噪声对照', 'G14_noise_raw.csv')


def score(model, thr, xs, ys, cand, goal, k, norm, budget):
    linf, l2, l0 = distances(xs, cand)
    dist = {'linf': linf * 255, 'l2': l2, 'l0_pixel': l0.double()}[norm]
    with torch.inference_mode():
        _, _, dec = decide(model(cand), thr)
    t = (ys + 1) % k
    hit = achieved(dec, goal, ys, t if goal == 'T' else None) & (dist <= budget + TOL * (255 if norm == 'linf' else 1))
    return int(hit.sum())


def g19(tag, replot=False):
    rows = []
    for key, lab, _ in ([] if replot else DATASETS[:2]):
        for arch in ARCHS:
            model, thr, xs, ys, ids, k = eligible(key, arch)
            eps = 4 if key == 'cifar10' else 16
            for steps in (1, 2, 5, 10, 20, 40):
                t0 = perf_counter()
                adv, _ = gradient.run('A02', model, xs, ys, 'U', eps / 255, thr, None, {'steps': steps})
                ms = (perf_counter() - t0) * 1000 / len(xs)
                rows.append(dict(dataset=lab, model=arch, study='PGD 步数', value=steps, budget=f'L∞ {eps}/255',
                                 S=score(model, thr, xs, ys, adv, 'U', k, 'linf', eps), M=len(xs), ms_per_image=ms))
            for mu in (0.0, 0.25, 0.5, 0.75, 1.0):
                t0 = perf_counter()
                adv, _ = gradient.run('A03', model, xs, ys, 'U', eps / 255, thr, None, {'momentum': mu})
                ms = (perf_counter() - t0) * 1000 / len(xs)
                rows.append(dict(dataset=lab, model=arch, study='MI-FGSM 动量 μ', value=mu, budget=f'L∞ {eps}/255',
                                 S=score(model, thr, xs, ys, adv, 'U', k, 'linf', eps), M=len(xs), ms_per_image=ms))
            l2b = 1.0 if key == 'cifar10' else 2.0
            for steps in (25, 50, 100, 200):
                t0 = perf_counter()
                cands, _ = cw.run(model, xs, ys, 'U', thr, None, {'steps': steps})
                ms = (perf_counter() - t0) * 1000 / len(xs)
                filled = torch.cat([c if c is not None else xs[j:j + 1] for j, c in enumerate(cands)])
                rows.append(dict(dataset=lab, model=arch, study='C&W 每轮步数', value=steps, budget=f'L2 {l2b}',
                                 S=score(model, thr, xs, ys, filled, 'U', k, 'l2', l2b), M=len(xs), ms_per_image=ms))
            print('ablation', lab, arch, flush=True)
    out = D['05'] / tag / 'G19_过程与消融'
    out.mkdir(parents=True, exist_ok=True)
    if replot:
        df = pd.read_csv(out / 'G19_ablation_raw.csv')
    else:
        df = pd.DataFrame(rows)
        df.to_csv(out / 'G19_ablation_raw.csv', index=False, encoding='utf-8-sig')
    studies = ['PGD 步数', 'MI-FGSM 动量 μ', 'C&W 每轮步数']
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for j, st in enumerate(studies):
        for i, metric in enumerate(['asr', 'ms']):
            ax = axes[i, j]
            for (lab, arch), g in df[df.study == st].groupby(['dataset', 'model']):
                g = g.sort_values('value')
                col = {'cnn': '#257de0', 'resnet18_narrow': '#f47230', 'vit_conv64': '#00b894'}[arch]
                ls = '-' if lab == 'CIFAR-10' else '--'
                y = g.S / g.M * 100 if metric == 'asr' else g.ms_per_image
                ax.plot(g.value, y, color=col, ls=ls, marker='o', ms=4, lw=1.5, label=f'{lab} {ARCH_LABEL[arch]}')
            if st != 'MI-FGSM 动量 μ':
                ax.set_xscale('log', base=2)
                ax.set_xticks(sorted(df[df.study == st].value.unique()), [f'{v:g}' for v in sorted(df[df.study == st].value.unique())])
                ax.minorticks_off()
            ax.set_xlabel(st)
            ax.set_ylabel('U 达成率（%）' if metric == 'asr' else '单图耗时（毫秒，批均摊）')
            if i == 0:
                sub = df[df.study == st]
                bc = sub[sub.dataset == 'CIFAR-10'].budget.iloc[0]
                bm = sub[sub.dataset == 'MNIST'].budget.iloc[0]
                ax.set_title(f'{st}（CIFAR-10 {bc}；MNIST {bm}）', fontsize=9)
    axes[0, 2].legend(fontsize=6.5, loc='upper left', bbox_to_anchor=(1.01, 1))
    fig.suptitle('G19 固定预算的过程消融（一次只改一个因素；实线 CIFAR-10、虚线 MNIST；主报告清单全部合格样本；耗时为本机批均摊，与其他任务并行，只看量级）', y=1.01)
    fig.tight_layout()
    save(fig, out, 'G19_ablation', df.to_dict('records'), '迭代、动量、C&W 步数消融', 'G19_ablation_raw.csv')


if __name__ == '__main__':
    tag = sys.argv[1] if len(sys.argv) > 1 else 'main100'
    replot = '--replot' in sys.argv
    g14(tag, replot)
    g19(tag, replot)
    flush_assets(f'm04_{tag}')

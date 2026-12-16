"""P2-01 cross-seed stability of the randomized methods (PGD, Square Attack, HopSkipJump) on the
acceptance list (ranks 5-8): seed 42 from the main run plus seeds 1, 2, 3.

python m07_seeds.py <seed-42 results root> <results_seeds root>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import COLOR, D, DATASETS, NAME, flush_assets, plt, save

CODES = ['A02', 'A07', 'A08']


def load(root, seed, codes):
    frames = []
    for f in Path(root).glob('*/*/*/s*of*/records.csv'):
        if f.parts[-3] not in codes:
            continue
        r = pd.read_csv(f, usecols=['dataset', 'model', 'method_code', 'goal', 'level', 'sample_id', 'repeat_id', 'success',
                                    'adv_decision'])
        frames.append(r[r.repeat_id == 1])
    df = pd.concat(frames, ignore_index=True)
    df['success'] = df.success.astype(str).str.lower().eq('true')
    df['seed'] = seed
    return df


def main(root42, seeds_root):
    parts = [load(root42, 42, CODES)] + [load(Path(seeds_root) / f'seed{s}', s, CODES) for s in (1, 2, 3)]
    df = pd.concat(parts, ignore_index=True)
    asr = df.groupby(['dataset', 'method_code', 'goal', 'level', 'seed']).success.agg(['sum', 'count']).reset_index()
    asr['ASR'] = asr['sum'] / asr['count']
    stab = asr.groupby(['dataset', 'method_code', 'goal', 'level']).agg(
        seeds=('seed', 'nunique'), M=('count', 'first'), mean=('ASR', 'mean'), sd=('ASR', 'std'), min=('ASR', 'min'),
        max=('ASR', 'max')).reset_index()
    stab['range_pp'] = (stab['max'] - stab['min']) * 100
    piv = df.pivot_table(index=['dataset', 'model', 'method_code', 'goal', 'level', 'sample_id'], columns='seed',
                         values='success', aggfunc='first').dropna()
    agree = piv.apply(lambda r: r.nunique() == 1, axis=1).groupby(level=['dataset', 'method_code', 'goal', 'level']).mean()
    stab = stab.merge(agree.rename('per_image_all_seeds_agree').reset_index(), on=['dataset', 'method_code', 'goal', 'level'])
    out = D['05'] / 'P2-01_随机种子稳定性'
    out.mkdir(parents=True, exist_ok=True)
    asr.to_csv(out / 'P2-01_asr_by_seed.csv', index=False, encoding='utf-8-sig')
    fig, axes = plt.subplots(3, 3, figsize=(11, 7.5), sharey=True)
    for i, (key, lab, _) in enumerate(DATASETS):
        for j, goal in enumerate('UTR'):
            ax = axes[i, j]
            for code in CODES:
                s = stab[(stab.dataset == lab) & (stab.method_code == code) & (stab.goal == goal)].sort_values('level')
                if s.empty:
                    continue
                x = np.arange(1, 6)
                ax.plot(x, s['mean'] * 100, color=COLOR[code], marker='o', ms=4, label=NAME[code])
                ax.fill_between(x, s['min'] * 100, s['max'] * 100, color=COLOR[code], alpha=0.18, lw=0)
            ax.set_xticks(range(1, 6), [f'S{v}' for v in range(1, 6)])
            ax.set_ylim(-3, 103)
            if i == 0:
                ax.set_title(f'目标 {goal}')
            if j == 0:
                ax.set_ylabel(f'{lab}\nASR（%）')
    axes[0, 2].legend(fontsize=7.5)
    fig.suptitle('P2-01 跨随机种子稳定性（种子 42、1、2、3；线为均值，阴影为最小–最大；验收清单，三模型合并）。'
                 '同种子重复不扩大样本量', y=1.01)
    fig.tight_layout()
    save(fig, out, 'P2-01_seed_stability', stab.to_dict('records'), '随机种子稳定性', 'P2-01_asr_by_seed.csv')
    flush_assets('m07')
    print(stab.range_pp.describe())


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

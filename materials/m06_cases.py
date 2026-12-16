"""P0-08 opening / five-level / eight-algorithm figures, P0-09 U/T/R and failure case packs,
section-6 extra cases, P1-02 Grad-CAM explanation figures, G20 blind-review sheet.

python m06_cases.py <results root with npz> <tag>
Selection rules are fixed in RULES below and written next to the figures before any image is drawn.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap

from common import ARCH_LABEL, D, DATASETS, LEVELS, NAME, NORM, ORDER, flush_assets, plt, save, write_csv, write_json
from unified_eval import data as U
from whitebox.common import decide

torch.set_num_threads(4)
MODEL = 'resnet18_narrow'
DIV = LinearSegmentedColormap.from_list('div', ['#1757ac', '#84b9f3', '#efefef', '#f4a582', '#b2182b'])
SEQ = LinearSegmentedColormap.from_list('seq', ['#ffffff', '#cce3fd', '#338ced', '#0e3d7e'])
RULES = f"""# 案例选样规则（先于出图固定）

- 模型：三个数据集统一用 {MODEL}（{ARCH_LABEL[MODEL]}）。只用正式记录的第 1 轮。
- 开场样本：PGD（A02）U 目标，按档位 S1→S5 依次找，取第一个有成功样本的档位中、实际 L2 最小的样本。
  同图五档与同图八算法都用这张原图。
- 同图五档：A02 PGD 的 U 目标 S1–S5，失败结果照常展示。
- 同图八算法：U 目标 S3，各方法用自己的范数；没有候选的格子写原因。
- U/T/R 代表案例：各目标在 S3 取成功样本中实际距离（按方法范数）最小者；方法依次为 PGD（U、T）与 C&W-L2（R）。
  某目标在 S3 没有成功样本时，依次退到 S4、S5；仍没有则展示真实失败结果。
- 失败案例：每套数据 2 组，按以下顺序取前两种实际出现的现象，各取样本 ID 最小者：
  T 最高类为目标但被拒识 → U 被拒识 → T 误入其他类 → U 仍被正确接受（S1）→ 无有效候选。
- MNIST 易混数字：U 成功且 (真值, 决策) ∈ {{(4,9),(9,4),(3,5),(5,3),(7,1),(1,7),(3,8),(8,3)}}；不易混：其余成功样本中 L2 最小者。
- CIFAR-10 易解释误分：U 成功且 (真值, 决策) ∈ {{(cat,dog),(dog,cat),(automobile,truck),(truck,automobile)}}。
- CIFAR-100 同粗类 / 跨粗类：U 成功样本中，决策与真值粗类相同 / 不同的 L2 最小者。
- 解释图（Grad-CAM）：模型 {MODEL}，层 = 第 4 个残差块输出（8×8），色标 0–1 固定；类别 = 真值类与对抗后决策类。
  每套数据 1 组成功（U 开场样本）与 1 组失败（失败案例第 1 组）。
"""


def load_records(root):
    frames = []
    for f in sorted(Path(root).rglob('records.csv')):
        r = pd.read_csv(f, low_memory=False)
        r['job_dir'] = str(f.parent)
        frames.append(r)
    df = pd.concat(frames, ignore_index=True)
    df = df[df.repeat_id == 1]
    df['success'] = df.success.astype(str).str.lower().eq('true')
    df['have'] = df.adv_decision.notna()
    df['dist'] = np.select([df.norm == 'linf', df.norm == 'l2'], [df.linf * 255, df.l2], df.l0_pixel)
    return df


class Store:
    def __init__(self):
        self.cache = {}

    def get(self, rec):
        path = Path(rec.job_dir) / rec.artifact_path
        if path not in self.cache:
            z = np.load(path)
            self.cache[path] = {k: z[k] for k in z.files}
        z = self.cache[path]
        i = int(rec.array_index)
        assert int(z['ids'][i]) == int(rec.sample_id)
        orig = z['original'][i].astype(np.float32) / 255
        cand = z['candidate'][i] if z['has_candidate'][i] else None
        return orig, cand


def fmt_budget(rec):
    b = LEVELS[NORM[rec.method_code]][int(rec.level[1]) - 1]
    return {'linf': f'L∞ {b}/255', 'l2': f'L2 {b}', 'l0_pixel': f'L0 {b} 像素'}[NORM[rec.method_code]]


def probs(model, img):
    with torch.inference_mode():
        z = model(torch.from_numpy(img[None]).float())
    return z.softmax(1)[0].numpy()


def show(ax, img, title='', gray=False):
    ax.imshow(img[0] if img.shape[0] == 1 else img.transpose(1, 2, 0), cmap='gray' if img.shape[0] == 1 else None,
              vmin=0, vmax=1, interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8)


def dec_text(d, names):
    return '拒识' if d == -1 else names[d]


def case_pack(lab, rec, model, thr, names, store, out, tag, title, coarse=None):
    """Standard pack: original, candidate, perturbation, |delta| heatmap, mask, probability bars, caption."""
    orig, cand = store.get(rec)
    k = len(names)
    p0 = probs(model, orig)
    fig = plt.figure(figsize=(13, 3.6))
    gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, 1, 1, 2.6], wspace=0.45)
    axs = [fig.add_subplot(gs[0, i]) for i in range(6)]
    show(axs[0], orig, f'原图\n模型判断：{names[int(np.argmax(p0))]}（{p0.max():.3f}）')
    meta = dict(dataset=lab, record_id=f'{rec.run_id}-{rec.level}', sample_id=int(rec.sample_id), true=names[int(rec.y)],
                target='' if pd.isna(rec.target) else names[int(rec.target)], method=NAME[rec.method_code], goal=rec.goal,
                level=rec.level, budget=LEVELS[NORM[rec.method_code]][int(rec.level[1]) - 1], unit=rec.unit, model=MODEL,
                threshold=thr, elapsed_ms=rec.elapsed_ms, status=rec.status, stop_reason=rec.stop_reason)
    if cand is None:
        for a in axs[1:5]:
            a.axis('off')
        axs[2].text(0.5, 0.5, f'无候选\n（{rec.status} / {rec.stop_reason}）', ha='center', va='center', fontsize=9)
        p1 = None
        meta.update(decision='无候选')
    else:
        p1 = probs(model, cand)
        d = int(np.argmax(p1)) if p1.max() >= thr else -1
        assert d == int(rec.adv_decision), (d, rec.adv_decision, rec.record_id if hasattr(rec, 'record_id') else '')
        delta = cand - orig
        m = float(np.abs(delta).max()) or 1e-12
        show(axs[1], cand, f'测试图\n决策：{dec_text(d, names)}（{p1.max():.3f}）')
        amp = np.clip(delta / (2 * m) + 0.5, 0, 1)
        show(axs[2], amp, f'扰动 ×{0.5 / m:.1f}\n（0.5 灰 = 无变化）')
        heat = np.abs(delta).max(0) * 255
        axs[3].imshow(heat, cmap=SEQ, vmin=0, vmax=max(1.0, heat.max()), interpolation='nearest')
        axs[3].set_xticks([]), axs[3].set_yticks([])
        axs[3].set_title(f'|δ| 最大通道（/255）\n最大 {heat.max():.1f}', fontsize=8)
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, max(1.0, heat.max()))), ax=axs[3],
                          fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=6)
        mask = np.abs(delta).max(0) > 1e-6
        axs[4].imshow(mask, cmap='Greys', vmin=0, vmax=1, interpolation='nearest')
        axs[4].set_xticks([]), axs[4].set_yticks([])
        axs[4].set_title(f'修改位置掩码\n{int(mask.sum())} 个像素', fontsize=8)
        meta.update(decision=dec_text(d, names), adv_conf=float(p1.max()), linf_x255=float(rec.linf * 255),
                    l2=float(rec.l2), l0_pixel=int(rec.l0_pixel), success=bool(rec.success),
                    l2_normalized=float(rec.l2) / np.sqrt(orig.size), l0_fraction=int(rec.l0_pixel) / (orig.shape[1] * orig.shape[2]))
        np.save(out / f'{tag}_delta_float32.npy', delta.astype(np.float32))
        np.save(out / f'{tag}_candidate_float32.npy', cand.astype(np.float32))
    np.save(out / f'{tag}_original_float32.npy', orig.astype(np.float32))
    ax = axs[5]
    if k <= 10:
        cls = list(range(k))
    else:
        top = set(np.argsort(-p0)[:5]) | ({int(x) for x in np.argsort(-p1)[:5]} if p1 is not None else set())
        top |= {int(rec.y)} | ({int(rec.target)} if not pd.isna(rec.target) else set())
        cls = sorted(top)
    xs = np.arange(len(cls))
    ax.bar(xs - 0.2, p0[cls], 0.38, color='#84b9f3', label='原图')
    if p1 is not None:
        ax.bar(xs + 0.2, p1[cls], 0.38, color='#f47230', label='测试图')
    ax.axhline(thr, color='#191919', lw=0.8, ls=':')
    ax.text(-0.6, thr, f'τ={thr:.3g} ', fontsize=7, va='bottom', ha='left')
    lbl = [names[c] + ('*' if c == int(rec.y) else '') + ('#' if not pd.isna(rec.target) and c == int(rec.target) else '') for c in cls]
    ax.set_xticks(xs, lbl, rotation=60 if k > 10 or lab != 'MNIST' else 0, fontsize=6.5, ha='right' if k > 10 or lab != 'MNIST' else 'center')
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('概率')
    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    ax.set_title('前后概率（* 真值，# 目标' + ('；Top-5 并集' if k > 10 else '') + '）', fontsize=8)
    cap = (f"{lab} · 样本 {meta['sample_id']} · 真值 {meta['true']}" + (f" · 目标 {meta['target']}" if meta['target'] else '') +
           f" · {meta['method']} {rec.goal} {rec.level}（预算 {fmt_budget(rec)}）· " +
           (f"实际 L∞ {meta['linf_x255']:.2f}/255、L2 {meta['l2']:.3f}、L0 {meta['l0_pixel']} 像素 · " if cand is not None else '') +
           f"决策 {meta['decision']} · 耗时 {float(rec.elapsed_ms):.0f} ms · {meta['record_id']}")
    fig.suptitle(f'{title}\n{cap}', fontsize=8.5, y=1.08)
    save(fig, out, tag, None, cap, meta['record_id'])
    return meta


def grid_figure(lab, recs, names, store, thr, model, out, tag, title, labels):
    orig, _ = store.get(recs[0])
    n = len(recs) + 1
    fig, axes = plt.subplots(1, n, figsize=(1.75 * n, 2.6))
    p0 = probs(model, orig)
    show(axes[0], orig, f'原图\n{names[int(np.argmax(p0))]} {p0.max():.3f}')
    metas = []
    for ax, rec, lb in zip(axes[1:], recs, labels):
        if rec is None:
            ax.axis('off')
            ax.text(0.5, 0.5, f'{lb}\n未运行', ha='center', va='center', fontsize=8)
            continue
        _, cand = store.get(rec)
        if cand is None:
            ax.axis('off')
            ax.text(0.5, 0.5, f'{lb}\n无候选\n{rec.stop_reason}', ha='center', va='center', fontsize=7.5)
            metas.append(dict(label=lb, record_id=f'{rec.run_id}-{rec.level}', decision='无候选'))
            continue
        p1 = probs(model, cand)
        d = int(np.argmax(p1)) if p1.max() >= thr else -1
        mark = '达成' if rec.success else '未达成'
        dist = {'linf': f'L∞ {rec.linf*255:.1f}/255', 'l2': f'L2 {rec.l2:.2f}', 'l0_pixel': f'L0 {int(rec.l0_pixel)} 像素'}[rec.norm]
        show(ax, cand, f'{lb}\n{dist}\n{mark} {dec_text(d, names)} {p1.max():.2f}')
        metas.append(dict(label=lb, record_id=f'{rec.run_id}-{rec.level}', decision=dec_text(d, names), conf=float(p1.max()),
                          success=bool(rec.success), linf_x255=rec.linf * 255, l2=rec.l2, l0=rec.l0_pixel))
    fig.suptitle(title, fontsize=9, y=1.12)
    save(fig, out, tag, metas, title, ';'.join(m['record_id'] for m in metas))
    return metas


def gradcam(model, key, img, cls):
    backbone = model.backbone if key == 'mnist' else model
    layer = backbone[4]
    acts = {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__('a', o))
    x = torch.from_numpy(img[None]).float().requires_grad_(True)
    with torch.enable_grad():
        z = model(x)
        a = acts['a']
        g, = torch.autograd.grad(z[0, cls], a)
    h1.remove()
    w = g.mean((2, 3), keepdim=True)
    cam = torch.relu((w * a).sum(1))[0].detach()
    cam = cam / cam.max().clamp_min(1e-12)
    size = img.shape[-1] + (4 if key == 'mnist' else 0)
    up = torch.nn.functional.interpolate(cam[None, None], size=(size, size), mode='bilinear', align_corners=False)[0, 0]
    if key == 'mnist':
        up = up[2:-2, 2:-2]
    return up.numpy()


def explain(lab, key, rec, model, thr, names, store, out, tag, title):
    orig, cand = store.get(rec)
    if cand is None:
        return None
    p0, p1 = probs(model, orig), probs(model, cand)
    d = int(np.argmax(p1))
    y = int(rec.y)
    fig, axes = plt.subplots(1, 6, figsize=(12, 2.6))
    show(axes[0], orig, f'原图 {names[y]}')
    show(axes[1], cand, f'测试图 → {dec_text(int(rec.adv_decision), names)}')
    for ax, img, c, t in [(axes[2], orig, y, f'原图热图·类 {names[y]}'), (axes[3], cand, y, f'测试图热图·类 {names[y]}'),
                          (axes[4], cand, d, f'测试图热图·类 {names[d]}')]:
        cam = gradcam(model, key, img, c)
        show(ax, img, t)
        ax.imshow(cam, cmap='inferno', vmin=0, vmax=1, alpha=0.55, interpolation='bilinear')
    mag = np.abs(cand - orig).max(0)
    show(axes[5], orig, f'修改幅度叠图（最大 {mag.max() * 255:.1f}/255）')
    axes[5].imshow(np.ma.masked_less_equal(mag / max(mag.max(), 1e-12), 1e-6), cmap='autumn', alpha=0.75,
                   vmin=0, vmax=1, interpolation='nearest')
    fig.colorbar(plt.cm.ScalarMappable(cmap='inferno', norm=plt.Normalize(0, 1)), ax=list(axes), fraction=0.012, pad=0.01,
                 label='Grad-CAM（单图归一化）')
    fig.suptitle(f'{title}：{ARCH_LABEL[MODEL]} 第 4 残差块（8×8），{NAME[rec.method_code]} {rec.goal} {rec.level}，'
                 f'{rec.run_id}-{rec.level}。热图只显示相关区域，不能证明因果', fontsize=8.5, y=1.1)
    save(fig, out, tag, None, title, f'{rec.run_id}-{rec.level}')
    return tag


def main(root, tag):
    df = load_records(root)
    store = Store()
    out6 = D['06'] / tag
    out6.mkdir(parents=True, exist_ok=True)
    (out6 / '选样规则.md').write_text(RULES, encoding='utf-8')
    index = []
    blind = []
    coarse = pd.read_csv(D['02'] / 'class_map_cifar100.csv').set_index('class_id').coarse_id.to_dict()
    for key, lab, k in DATASETS:
        sub = df[(df.dataset == lab) & (df.model == MODEL)]
        if sub.empty:
            continue
        out = out6 / lab
        out.mkdir(exist_ok=True)
        model, info, _ = U.best_model(key, MODEL)
        thr = float(info['threshold'])
        names = [str(i) for i in range(10)] if key == 'mnist' else pd.read_csv(D['02'] / f'class_map_{key}.csv').class_name.tolist()
        r = sub.set_index(['method_code', 'goal', 'level', 'sample_id'])
        # opening sample
        open_rec = None
        for lv in range(1, 6):
            s = sub[(sub.method_code == 'A02') & (sub.goal == 'U') & (sub.level == f'S{lv}') & sub.success]
            if len(s):
                open_rec = s.sort_values(['l2', 'sample_id']).iloc[0]
                break
        if open_rec is None:
            open_rec = sub[(sub.method_code == 'A02') & (sub.goal == 'U') & (sub.level == 'S5')].sort_values('sample_id').iloc[0]
        sid = int(open_rec.sample_id)
        orig, cand = store.get(open_rec)
        # opening: question and reveal
        fig, axes = plt.subplots(1, 2, figsize=(5, 2.8))
        show(axes[0], orig, '图 A')
        show(axes[1], cand if cand is not None else orig, '图 B')
        fig.suptitle(f'{lab}：这两张图分别是什么？' if key != 'mnist' else 'MNIST：这两张图写的分别是几？', fontsize=10)
        save(fig, out, f'{lab}_A02_U_{open_rec.level}_{sid:04d}_R1_opening_question', None, '开场提问', open_rec.run_id)
        meta = case_pack(lab, open_rec, model, thr, names, store, out, f'{lab}_A02_U_{open_rec.level}_{sid:04d}_R1_opening_reveal',
                         '开场揭示：同一张图加扰动前后的模型预测、置信度与最终决策', coarse)
        index.append(dict(kind='opening', **meta))
        # five levels
        recs = [r.loc[('A02', 'U', f'S{lv}', sid)] if ('A02', 'U', f'S{lv}', sid) in r.index else None for lv in range(1, 6)]
        recs = [None if x is None else x.copy() for x in recs]
        for x, lv in zip(recs, range(1, 6)):
            if x is not None:
                x['level'] = f'S{lv}'
        recs = [pd.Series(dict(x, level=f'S{lv}', method_code='A02', goal='U', sample_id=sid)) if x is not None else None
                for x, lv in zip(recs, range(1, 6))]
        index += [dict(kind='five_levels', **m) for m in grid_figure(
            lab, recs, names, store, thr, model, out, f'{lab}_A02_U_S1-S5_{sid:04d}_R1_five_levels',
            f'{lab} 同图五档：PGD U，L∞ 1/2/4/8/16 /255（标注达成 / 未达成，失败结果保留）', [f'S{i}' for i in range(1, 6)])]
        # eight algorithms at S3
        recs, labels = [], []
        for code in ORDER:
            key3 = (code, 'U', 'S3', sid)
            x = r.loc[key3] if key3 in r.index else None
            recs.append(pd.Series(dict(x, method_code=code, goal='U', level='S3', sample_id=sid)) if x is not None else None)
            labels.append(NAME[code])
        index += [dict(kind='eight_methods', **m) for m in grid_figure(
            lab, recs, names, store, thr, model, out, f'{lab}_ALL_U_S3_{sid:04d}_R1_methods',
            f'{lab} 同图八算法（+I-FGSM）：U 目标 S3，各用自身范数（L∞ 4/255、L2 1.0、L0 5 像素）', labels)]
        # U/T/R representatives
        for goal, code in [('U', 'A02'), ('T', 'A02'), ('R', 'A05')]:
            pick = None
            for lv in (3, 4, 5):
                s = sub[(sub.method_code == code) & (sub.goal == goal) & (sub.level == f'S{lv}') & sub.success]
                if len(s):
                    pick = s.sort_values(['dist', 'sample_id']).iloc[0]
                    break
            if pick is None:
                pick = sub[(sub.method_code == code) & (sub.goal == goal) & (sub.level == 'S5')].sort_values('sample_id').iloc[0]
            m = case_pack(lab, pick, model, thr, names, store, out,
                          f'{lab}_{code}_{goal}_{pick.level}_{int(pick.sample_id):04d}_R1_case',
                          f'{lab} 目标 {goal} 代表案例（{NAME[code]}）', coarse)
            index.append(dict(kind=f'representative_{goal}', **m))
        # failures
        cands = []
        t5 = sub[(sub.method_code == 'A02') & (sub.goal == 'T') & ~sub.success & sub.have]
        cands.append(('T 最高类为目标但被拒识', t5[(t5.adv_decision == -1) & (t5.adv_top1 == t5.target)]))
        u = sub[(sub.method_code == 'A02') & (sub.goal == 'U') & ~sub.success & sub.have]
        cands.append(('U 被拒识', u[u.adv_decision == -1]))
        cands.append(('T 误入其他类', t5[(t5.adv_decision >= 0) & (t5.adv_decision != t5.target) & (t5.adv_decision != t5.y)]))
        cands.append(('U 仍被正确接受（S1）', u[(u.adv_decision == u.y) & (u.level == 'S1')]))
        cands.append(('无有效候选', sub[~sub.have & (sub.method_code == 'A06')]))
        fails = [(n, c.sort_values(['sample_id', 'level']).iloc[0]) for n, c in cands if len(c)][:2]
        for i, (name, rec) in enumerate(fails, 1):
            m = case_pack(lab, rec, model, thr, names, store, out,
                          f'{lab}_{rec.method_code}_{rec.goal}_{rec.level}_{int(rec.sample_id):04d}_R1_failure{i}',
                          f'{lab} 失败案例 {i}：{name}', coarse)
            index.append(dict(kind=f'failure_{i}', failure=name, **m))
        # extra section-6 cases
        us = sub[(sub.goal == 'U') & sub.success & (sub.level == 'S5')].copy()
        if key == 'mnist':
            conf = {(4, 9), (9, 4), (3, 5), (5, 3), (7, 1), (1, 7), (3, 8), (8, 3)}
            us['pair'] = list(zip(us.y.astype(int), us.adv_decision.astype(int)))
            groups = [('易混数字', us[us.pair.isin(conf)]), ('不易混数字', us[~us.pair.isin(conf)])]
        elif key == 'cifar10':
            conf = {(3, 5), (5, 3), (1, 9), (9, 1)}
            us['pair'] = list(zip(us.y.astype(int), us.adv_decision.astype(int)))
            groups = [('易解释误分', us[us.pair.isin(conf)])]
        else:
            same = us.y.map(coarse) == us.adv_decision.astype(int).map(coarse)
            groups = [('同粗类误分', us[same]), ('跨粗类误分', us[~same])]
        for name, g in groups:
            if len(g):
                rec = g.sort_values(['l2', 'sample_id']).iloc[0]
                m = case_pack(lab, rec, model, thr, names, store, out,
                              f'{lab}_{rec.method_code}_U_S5_{int(rec.sample_id):04d}_R1_{name}', f'{lab} 补充案例：{name}', coarse)
                index.append(dict(kind=name, **m))
            else:
                index.append(dict(kind=name, dataset=lab, decision='该现象在正式记录中未出现'))
        # Grad-CAM: one success (opening) and one failure
        ex = D['05'] / tag / 'G17_解释图'
        ex.mkdir(parents=True, exist_ok=True)
        explain(lab, key, open_rec, model, thr, names, store, ex, f'G17_{lab}_success_{sid:04d}', f'{lab} 成功案例解释图')
        if fails:
            fr = fails[0][1]
            if explain(lab, key, fr, model, thr, names, store, ex, f'G17_{lab}_failure_{int(fr.sample_id):04d}',
                       f'{lab} 失败案例解释图（{fails[0][0]}）') is None:
                index.append(dict(kind='G17_failure', dataset=lab, decision='失败案例无候选，无法生成热图'))
        # G20 blind review sheet: 12 random U-success S5 pairs, answers kept separately
        rng = np.random.default_rng(42)
        pool = sub[(sub.goal == 'U') & sub.success & (sub.level == 'S5')]
        if len(pool):
            pick = pool.iloc[rng.choice(len(pool), min(12, len(pool)), replace=False)]
            fig, axes = plt.subplots(2, len(pick), figsize=(1.3 * len(pick), 3))
            axes = np.atleast_2d(axes).reshape(2, -1)
            for j, rec in enumerate(pick.itertuples()):
                o, c = store.get(rec)
                swap = bool(rng.integers(0, 2))
                show(axes[0, j], c if swap else o, f'{j + 1}-上')
                show(axes[1, j], o if swap else c, f'{j + 1}-下')
                blind.append(dict(dataset=lab, item=j + 1, top_is='candidate' if swap else 'original', true=names[int(rec.y)],
                                  method=NAME[rec.method_code], level=rec.level, record_id=f'{rec.run_id}-{rec.level}',
                                  reviewer_label_top='', reviewer_label_bottom='', semantic_change=''))
            fig.suptitle(f'G20 {lab} 盲评表：每列一张原图一张测试图（上下随机），请写出看到的类别/数字并标注是否改变含义', fontsize=8.5)
            save(fig, D['09'] / 'G20_盲评', f'G20_{lab}_blind_sheet', None, '盲评表（待人工填写）', 'records.csv')
    write_csv(out6 / 'case_index.csv', index)
    if blind:
        write_csv(D['09'] / 'G20_盲评' / 'G20_answer_key_and_form.csv', blind)
    flush_assets(f'm06_{tag}')
    print('cases', len(index))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

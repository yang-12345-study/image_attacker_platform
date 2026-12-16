"""P0-02 data lists and mosaics, P0-03 model tables and clean baselines (G01), training curves,
clean confusion matrices, clean threshold sensitivity (G15 part 1)."""
import pickle
import platform
import tarfile
from time import perf_counter

import numpy as np
import torch

from common import (ARCH_LABEL, ARCHS, D, DATASETS, OUT, REPO, TEXT2, write_csv, write_json, save, plt,
                    flush_assets, sha256_bytes)
from unified_eval import data as U
import cifar

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
LISTS = {'debug10': (0, 1), 'accept40': (4, 8), 'main100': (0, 10)}
LIST_LABEL = {'debug10': '联调（每类第 1 张）', 'accept40': '验收（每类第 5–8 张，已发布清单）',
              'main100': '主报告（每类第 1–10 张）'}


def coarse_map():
    with tarfile.open(REPO.parent / 'cifar-100-python.tar.gz', 'r|gz') as tf:
        got = {}
        for m in tf:
            n = m.name.split('/')[-1]
            if n in ('test', 'meta') and m.isfile():
                got[n] = pickle.loads(tf.extractfile(m).read(), encoding='latin1')
    fine, coarse = np.array(got['test']['fine_labels']), np.array(got['test']['coarse_labels'])
    mapping = {int(f): int(coarse[fine == f][0]) for f in range(100)}
    return mapping, got['meta']['coarse_label_names']


def validation(name):
    if name == 'mnist':
        x, y = U._mnist().read_data('train')
        _, val = U._mnist().split_ids(y)
    else:
        n = 10 if name == 'cifar10' else 100
        x, y, _ = cifar.archive(n, True)
        val = torch.from_numpy(cifar.stratified(y, n)[:, :5000 // n].flatten())
    return x[val], y[val]


@torch.inference_mode()
def scores(model, x):
    return torch.cat([model(x[i:i + 500].float().div(255)).softmax(1) for i in range(0, len(x), 500)])


def mosaic(imgs, rows, cols, labels=None, title='', cell=0.55, gray=False, row_labels=None):
    fig, axes = plt.subplots(rows, cols, figsize=(cols * cell + (1.2 if row_labels else 0.2), rows * cell + 0.5))
    axes = np.atleast_2d(axes)
    for k, ax in enumerate(axes.flat):
        ax.set_axis_off()
        if k < len(imgs):
            im = imgs[k]
            ax.imshow(im[0] if gray else im.transpose(1, 2, 0), cmap='gray' if gray else None,
                      vmin=0, vmax=255, interpolation='nearest')
            if labels:
                ax.set_title(labels[k], fontsize=5.5, pad=1.5, color=TEXT2)
    if row_labels:
        for r, t in enumerate(row_labels):
            axes[r, 0].text(-0.15, 0.5, t, transform=axes[r, 0].transAxes, ha='right', va='center', fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.subplots_adjust(wspace=0.08, hspace=0.35 if labels else 0.08)
    return fig


def main():
    env = dict(local=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                          platform=platform.platform(), processor=platform.processor(),
                          cpu_count=__import__('os').cpu_count(), threads=4))
    cmap, cnames = coarse_map()
    model_rows, baseline_rows, list_rows, list_summary = [], [], [], []
    for key, label, k in DATASETS:
        x, y, names = U.test_set(key)
        ranks = {}
        rng = np.random.Generator(np.random.PCG64(42))
        order = [rng.permutation(np.flatnonzero(y.numpy() == c)) for c in range(k)]
        for c, g in enumerate(order):
            for r, i in enumerate(g[:10]):
                ranks[int(i)] = r + 1
        ids = {n: U.cohort(y, k, r) for n, r in LISTS.items()}
        assert set(ids['debug10']) <= set(ids['main100']) and set(ids['accept40']) <= set(ids['main100'])
        for n, v in ids.items():
            list_summary.append(dict(dataset=label, list=n, description=LIST_LABEL[n], images=len(v),
                                     per_class=len(v) // k, id_sha256=sha256_bytes(np.asarray(v, np.int64).tobytes()),
                                     rule='per class PCG64(42) permutation of test indices, class-major'))
        # class map
        rows = []
        for c in range(k):
            r = dict(dataset=label, class_id=c, class_name=names[c],
                     test_count=int((y == c).sum()))
            if key == 'cifar100':
                r.update(coarse_id=cmap[c], coarse_name=cnames[cmap[c]])
            rows.append(r)
        write_csv(D['02'] / f'class_map_{key}.csv', rows)
        man = []
        for i in ids['main100']:
            c = int(y[i])
            r = dict(dataset=label, split='test', sample_id=int(i), label=c, class_name=names[c],
                     rank_in_class=ranks[int(i)], in_debug10=int(i) in set(ids['debug10'].tolist()),
                     in_accept40=int(i) in set(ids['accept40'].tolist()), in_main100=True,
                     class_table='cifar meta' if key != 'mnist' else 'digits 0-9', list_version='2026-12-16')
            if key == 'cifar100':
                r.update(coarse_id=cmap[c], coarse_name=cnames[cmap[c]])
            man.append(r)
        write_csv(D['02'] / f'manifest_{key}.csv', man)
        # mosaics
        gray = key == 'mnist'
        if k == 10:
            first = [x[order[c][0]].numpy() for c in range(10)]
            save(mosaic(first, 1, 10, [names[c] for c in range(10)], f'{label} 每类 1 张（联调清单）',
                        cell=0.9, gray=gray), D['02'], f'{label}_mosaic_per_class')
            grid = [x[i].numpy() for i in ids['main100']]
            save(mosaic(grid, 10, 10, None, f'{label} 主报告清单 100 张（行=类别，列=类内序号 1–10）', gray=gray,
                        row_labels=list(names)), D['02'], f'{label}_mosaic_main100')
        else:
            first = [x[order[c][0]].numpy() for c in range(100)]
            save(mosaic(first, 10, 10, [names[c] for c in range(100)], 'CIFAR-100 全部 100 个细类各 1 张', cell=0.8),
                 D['02'], 'CIFAR-100_mosaic_all_classes')
            pick = [0, 8, 22, 30, 48, 58, 69, 76, 85, 95]
            grid = [x[i].numpy() for c in pick for i in order[c][:10]]
            save(mosaic(grid, 10, 10, None, 'CIFAR-100 正文节选：10 个细类 × 主报告清单 10 张',
                        row_labels=[f'{names[c]}（{cnames[cmap[c]]}）' for c in pick]), D['02'], 'CIFAR-100_mosaic_excerpt')
        # models
        vx, vy = validation(key)
        conf_store = {}
        for arch in ARCHS:
            model, info, path = U.best_model(key, arch)
            nparam = sum(p.numel() for p in model.parameters())
            sv = scores(model, vx)
            vconf, vpred = sv.max(1)
            thr = float(info['threshold'])
            recomputed = float(vconf.sort().values[250])
            t0 = perf_counter()
            st = scores(model, x)
            batch_ms = (perf_counter() - t0) * 1000 / len(x)
            single = []
            with torch.inference_mode():
                for i in ids['main100'][:50]:
                    t = perf_counter()
                    model(x[i:i + 1].float().div(255))
                    single.append((perf_counter() - t) * 1000)
            conf, pred = st.max(1)
            acc = conf >= thr
            correct = pred == y
            bins = np.linspace(0, 1, 16)
            ece = 0.0
            for lo, hi in zip(bins[:-1], bins[1:]):
                m = (conf > lo) & (conf <= hi)
                if m.any():
                    ece += m.float().mean().item() * abs(correct[m].float().mean().item() - conf[m].mean().item())
            conf_store[arch] = dict(val_conf=vconf.numpy(), val_correct=(vpred == vy).numpy(),
                                    test_conf=conf.numpy(), test_correct=correct.numpy(), thr=thr)
            np.savez_compressed(D['01'] / f'clean_scores_{key}_{arch}.npz', test_probs=st.numpy().astype(np.float32),
                                test_labels=y.numpy(), val_probs=sv.numpy().astype(np.float32), val_labels=vy.numpy())
            model_rows.append(dict(
                dataset=label, model=arch, display=ARCH_LABEL[arch], parameters=nparam,
                weight_file=str(path.relative_to(REPO)).replace('\\', '/'), weight_sha256=sha256_bytes(path.read_bytes()),
                source='本组自训（CPU，200 轮，按验证集准确率选最佳轮）', best_epoch=info['epoch'],
                max_epochs=info['max_epochs'], train_n=info['train_n'], val_n=info['val_n'],
                val_accuracy=info['val_accuracy'], threshold=thr, threshold_recomputed=recomputed,
                threshold_rule='验证集最大 softmax 升序第 251 个（约 95% 覆盖），测试阶段冻结',
                input=info['input'], preprocess=info.get('preprocess', '无'),
                normalization='(x-0.48)/0.25 在模型内部' + ('；CNN 先 2×2 平均池化' if arch == 'cnn' else ''),
                output_dim=k, augmentation=info.get('augmentation', '见训练脚本'),
                lr=info['lr'], eta_min=info['eta_min'], weight_decay=info['weight_decay'],
                label_smoothing=info['label_smoothing'], batch_size=info['batch_size'], train_torch=info['torch']))
            for scope, sel in [('full_test', np.arange(len(x)))] + [(n, v) for n, v in ids.items()]:
                sel = torch.as_tensor(sel)
                c, a = correct[sel], acc[sel]
                baseline_rows.append(dict(
                    dataset=label, model=arch, scope=scope, images=len(sel), accuracy=c.float().mean().item(),
                    coverage=a.float().mean().item(), accepted=int(a.sum()), correct_accepted=int((c & a).sum()),
                    wrong_accepted=int((~c & a).sum()), rejected=int((~a).sum()),
                    accepted_accuracy=(c & a).sum().item() / max(1, int(a.sum())),
                    eligible_M=int((c & a).sum()), ece_15bin=ece if scope == 'full_test' else '',
                    mean_conf=conf[sel].mean().item(), ms_per_image_batch500=batch_ms if scope == 'full_test' else '',
                    ms_single_median=float(np.median(single)) if scope == 'full_test' else ''))
            for i in ids['main100']:
                list_rows.append(dict(dataset=label, model=arch, sample_id=int(i), label=int(y[i]),
                                      class_name=names[int(y[i])], clean_pred=int(pred[i]), clean_conf=float(conf[i]),
                                      threshold=thr, accepted=bool(acc[i]), correct=bool(correct[i]),
                                      eligible=bool(acc[i] and correct[i]),
                                      decision=int(pred[i]) if acc[i] else -1,
                                      in_accept40=int(i) in set(ids['accept40'].tolist())))
            # clean confusion incl. reject column
            dec = torch.where(acc, pred, torch.full_like(pred, k))
            cm = np.zeros((k, k + 1), int)
            np.add.at(cm, (y.numpy(), dec.numpy()), 1)
            np.savetxt(D['05'] / f'G10_clean_confusion_{key}_{arch}.csv', cm, fmt='%d', delimiter=',',
                       header='rows=true class, cols=decision 0..K-1, last=rejected', comments='')
        # G15 clean threshold sensitivity
        grid = np.linspace(0, 1, 401)
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
        rows = []
        for ax, arch in zip(axes, ARCHS):
            s = conf_store[arch]
            for part, cf, cr, ls in [('val', s['val_conf'], s['val_correct'], '--'), ('test', s['test_conf'], s['test_correct'], '-')]:
                ca = np.array([((cf >= t) & cr).mean() for t in grid])
                wa = np.array([((cf >= t) & ~cr).mean() for t in grid])
                rj = np.array([(cf < t).mean() for t in grid])
                for t, a1, a2, a3 in zip(grid, ca, wa, rj):
                    rows.append(dict(dataset=label, model=arch, split=part, threshold=round(float(t), 4),
                                     correct_accepted=a1, wrong_accepted=a2, rejected=a3, coverage=1 - a3))
                if part == 'test':
                    ax.plot(grid, ca, color='#257de0', label='接受且正确')
                    ax.plot(grid, wa, color='#f47230', label='接受但错分')
                    ax.plot(grid, rj, color='#6a4ce2', label='拒识')
                else:
                    ax.plot(grid, 1 - rj, color='#999999', ls='--', lw=1.2, label='验证集覆盖率')
            ax.axvline(s['thr'], color='#191919', lw=1, ls=':')
            ax.text(s['thr'], 1.02, f"τ={s['thr']:.4g}", ha='center', fontsize=7.5, transform=ax.get_xaxis_transform())
            ax.set_title(ARCH_LABEL[arch], pad=14)
            ax.set_xlabel('拒识阈值 τ（最大 softmax 概率）')
            ax.set_xlim(0, 1)
        axes[0].set_ylabel('占全部测试原图的比例')
        axes[0].legend(fontsize=7.5, loc='center left')
        fig.suptitle(f'G15 {label} 原图：阈值与覆盖率、正确接受、错误接受、拒识（实线为测试集，虚线为验证集覆盖率）', y=1.06)
        save(fig, D['05'] / 'G15_阈值敏感性', f'G15_{label}_clean_threshold', rows,
             f'{label} 三个模型在完整测试集上的阈值曲线', 'clean_scores_*.npz')
    write_csv(D['01'] / 'model_info.csv', model_rows)
    write_csv(D['01'] / 'G01_baseline.csv', baseline_rows)
    write_csv(D['02'] / 'clean_predictions_main100.csv', list_rows)
    write_csv(D['02'] / 'lists.csv', list_summary)
    write_json(D['01'] / 'environment_local.json', env)
    curves()
    flush_assets('m01')


def curves():
    import json
    for key, label, k in DATASETS:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3))
        rows = []
        for arch, color in zip(ARCHS, ['#257de0', '#f47230', '#00b894']):
            if key == 'mnist':
                h = json.loads((REPO / 'mnist_models' / 'runs' / arch / 'history.json').read_text())
            else:
                h = json.loads((REPO / 'cifar_models' / 'history' / f'{arch}_{k}.json').read_text())
            e = [r['epoch'] for r in h]
            best = max(h, key=lambda r: r['val'])
            axes[0].plot(e, [r['val'] for r in h], color=color, lw=1.4, label=ARCH_LABEL[arch])
            axes[0].plot(best['epoch'], best['val'], 'o', color=color, ms=6, mec='white', mew=1.5)
            axes[1].plot(e, [r['loss'] for r in h], color=color, lw=1.4, label=ARCH_LABEL[arch])
            rows += [dict(dataset=label, model=arch, **r) for r in h]
        axes[0].set_title('验证集准确率（圆点 = 选中的最佳轮）')
        axes[1].set_title('训练损失')
        for ax in axes:
            ax.set_xlabel('训练轮次')
        axes[0].legend(fontsize=8)
        fig.suptitle(f'{label} 训练与验证曲线（200 轮）', y=1.03)
        save(fig, D['01'], f'{label}_training_curves', rows, f'{label} 三模型训练曲线', 'history.json')


if __name__ == '__main__':
    main()
    print('written to', OUT)

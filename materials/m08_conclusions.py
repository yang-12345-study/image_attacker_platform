"""P0-13 conclusion table (template sentences from the checklist), limitation table and source table.

python m08_conclusions.py <tag> [no-reject summary root]
"""
import json
import sys

import numpy as np
import pandas as pd

from common import D, DATASETS, LEVELS, NAME, NORM, ORDER, write_csv

UNIT = {'linf': '/255', 'l2': '（L2）', 'l0_pixel': ' 像素'}


def sentence(lab, models, M, goal, code, a, b, s1, s2, ms1, ms2, scope):
    n = NORM[code]
    ba, bb = LEVELS[n][a - 1], LEVELS[n][b - 1]
    d = (s2 - s1) / M * 100 if M else float('nan')
    t = (f'在{models}与 {lab} 的 {M} 张合格图片上，{goal} 任务用 {NAME[code]} 从 S{a}（{ba}{UNIT[n]}）调整到 '
         f'S{b}（{bb}{UNIT[n]}）后，达成数从 {s1} 变为 {s2}，相差 {d:.1f} 个百分点。')
    if ms1 == ms1 and ms2 == ms2:
        t += f'单图中位耗时 {ms1:.1f} → {ms2:.1f} ms。' if n == 'linf' else f'一次搜索单图中位耗时 {ms1:.1f} ms（五档共用）。'
    return t + f'该结论仅覆盖{scope}。'


def main(tag, noreject=None):
    pooled = pd.read_csv(D['04'] / tag / 'summary_pooled_models.csv')
    summ = pd.read_csv(D['04'] / tag / 'summary.csv')
    pairs = pd.read_csv(D['05'] / tag / 'G05_算法对比' / 'G05_paired_differences_S5.csv')
    cov = json.loads((D['04'] / tag / 'P0-06_coverage_summary.json').read_text(encoding='utf-8'))
    scope = {'main100': '主报告清单（每类第 1–10 张）、三个模型、冻结阈值、种子 42、每档最多 1000 次查询 / 60 秒',
             'accept40': '验收清单（每类第 5–8 张）、三个模型、冻结阈值、种子 42'}.get(tag, tag)
    rows = []
    models = 'CNN、ResNet18-narrow、ViT-conv64 三个模型合并'
    for _, lab, _ in DATASETS:
        for code in ORDER:
            for goal in 'UTR':
                p = pooled[(pooled.dataset == lab) & (pooled.method_code == code) & (pooled.goal == goal)].set_index('level')
                if len(p) < 5:
                    continue
                M = int(p.loc['S1', 'eligible_M'])
                s1, s5 = int(p.loc['S1', 'successes']), int(p.loc['S5', 'successes'])
                asr = p.ASR.reindex([f'S{i}' for i in range(1, 6)]).to_numpy()
                drops = [f'S{i}→S{i + 1}' for i in range(1, 5) if asr[i] < asr[i - 1]]
                exc = ('五档非单调：' + '、'.join(drops) + '（fixed 方法每档独立运行，允许波动，未手工改为单调）') if drops else ''
                by = summ[(summ.dataset == lab) & (summ.method_code == code) & (summ.goal == goal) & (summ.level == 'S5')]
                spread = by.ASR.max() - by.ASR.min()
                exc += ('；' if exc else '') + f'三模型 S5 差距 {spread * 100:.0f} 个百分点（' + '、'.join(
                    f'{m} {a * 100:.0f}%' for m, a in zip(by.model, by.ASR)) + '）'
                rows.append(dict(id=f'C-{lab}-{code}-{goal}', dataset=lab, method=NAME[code], goal=goal, M=M, S1=s1, S5=s5,
                                 delta_pp=(s5 - s1) / M * 100, ASR_S5=p.loc['S5', 'ASR'],
                                 sentence=sentence(lab, models, M, goal, code, 1, 5, s1, s5, p.loc['S1', 'median_ms'],
                                                   p.loc['S5', 'median_ms'], scope),
                                 exception_or_limit=exc, source=f'04_原始结果/{tag}/summary_pooled_models.csv；G03'))
    df = pd.DataFrame(rows)
    out = D['05'] / tag
    df.to_csv(out / 'P0-13_conclusions_all.csv', index=False, encoding='utf-8-sig')
    # headline findings
    head = []

    def add(title, text, source, limit):
        head.append(dict(no=len(head) + 1, finding=title, evidence=text, source=source, exception_or_limit=limit))

    add('覆盖', f"规范 360 项配置中 {cov['verified']} 项完成并验证（基础 {cov['basic']}、扩展 {cov['extension']}），另有 I-FGSM 45 项；"
        f"两轮共 {cov['records_r1']:,} 对记录，差异 {cov['repeat_mismatches']} 条。", 'P0-06 台账；G02；G16',
        '两轮使用同一种子、同一环境，只说明可复现，不扩大独立样本量。')
    for _, lab, _ in DATASETS:
        for norm in ['linf', 'l2']:
            sub = pooled[(pooled.dataset == lab) & (pooled.goal == 'U') & (pooled.level == 'S5') & pooled.method_code.map(NORM).eq(norm)]
            if sub.empty:
                continue
            best = sub.sort_values('ASR', ascending=False).iloc[0]
            pr = pairs[(pairs.dataset == lab) & (pairs.goal == 'U') & (pairs.norm == norm) &
                       ((pairs.method_a == best.method) | (pairs.method_b == best.method))]
            txt = f"{lab} U 目标 S5、{ {'linf': 'L∞ 16/255', 'l2': 'L2 2.0'}[norm]}：{best.method} 最高，{int(best.successes)}/{int(best.eligible_M)}（{best.ASR * 100:.1f}%）。"
            if len(pr):
                r = pr.iloc[(pr.diff_pp.abs()).argmin()]
                other = r.method_b if r.method_a == best.method else r.method_a
                sign = 1 if r.method_a == best.method else -1
                txt += (f"与最接近的 {other} 在同一批 {int(r.n_pairs)} 张图上配对相差 {sign * r.diff_pp:.1f} 个百分点"
                        f"（分层自助 95% 区间 {min(sign * r.ci_lo_pp, sign * r.ci_hi_pp):.1f}–{max(sign * r.ci_lo_pp, sign * r.ci_hi_pp):.1f}）。")
            add(f'{lab} {norm} 方法比较', txt, 'G05；G05_paired_differences_S5.csv', '只在同一范数内比较；不同范数的档位强度不等价。')
        for code in ['A02', 'A05']:
            p = pooled[(pooled.dataset == lab) & (pooled.method_code == code) & (pooled.level == 'S5')].set_index('goal')
            if len(p) == 3:
                add(f'{lab} 三种目标难度（{NAME[code]}）',
                    f"S5 下 U {p.loc['U', 'ASR'] * 100:.1f}%、T {p.loc['T', 'ASR'] * 100:.1f}%、R {p.loc['R', 'ASR'] * 100:.1f}%"
                    f"（M={int(p.loc['U', 'eligible_M'])}）。", 'G06', 'U、T、R 按任务分组，三者不能相加；有拒识时 1−ASR 不等于鲁棒准确率。')
    m = pooled[(pooled.dataset == 'MNIST') & (pooled.goal.isin(['U', 'R'])) & (pooled.level == 'S5')]
    if len(m):
        u = m[m.goal == 'U'].sort_values('ASR', ascending=False).iloc[0]
        r = m[m.goal == 'R'].sort_values('ASR', ascending=False).iloc[0]
        add('MNIST 拒识效应', f"MNIST 上 R 容易而 U 难：S5 最高 R 为 {r.method} {r.ASR * 100:.1f}%，最高 U 为 {u.method} {u.ASR * 100:.1f}%。"
            '原因是阈值高（CNN 0.99959，另两模型约 0.952）：错分输出必须以很高置信度被接受。',
            'G03；G15；补充评测（关闭拒识）', '关闭拒识的补充实验只用验收清单；它说明阈值效应，不替代主结果。')
    if noreject is not None:
        nr = pd.read_csv(noreject)
        add('关闭拒识补充', '关闭拒识后（验收清单），MNIST U 最高值：' + '、'.join(
            f"{r.method} {r.success_pct:.1f}%" for r in nr[(nr.dataset == 'MNIST') & (nr.goal == 'U')].sort_values(
                'success_pct', ascending=False).head(3).itertuples()) + '（五档合并）。', 'unified_eval/results/no_reject/overview.csv',
            'R 不适用；分母只要求原图分类正确。')
    try:
        nz = pd.read_csv(D['05'] / tag / 'G14_噪声对照' / 'G14_noise_summary.csv')
        top = nz.groupby('dataset').U_rate.max()
        add('噪声对照', '同预算随机噪声的 U 达成率最高只有：' + '、'.join(f'{k} {v * 100:.1f}%' for k, v in top.items()) +
            '，远低于优化方法；说明攻击效果来自优化方向而非扰动幅度本身。', 'G14', '噪声每种只取 3 个种子；不计入八算法。')
    except FileNotFoundError:
        pass
    try:
        st = pd.read_csv(D['05'] / 'P2-01_随机种子稳定性' / 'P2-01_seed_stability.csv')
        w = st.sort_values('range_pp', ascending=False).iloc[0]
        add('随机种子稳定性', f"PGD、Square Attack、HopSkipJump 在种子 42/1/2/3 下，{len(st)} 个配置的 ASR 极差中位数 "
            f"{st.range_pp.median():.1f} 个百分点，最大 {w.range_pp:.1f}（{w.dataset} {NAME[w.method_code]} {w.goal} {w.level}，M={int(w.M)}）。",
            'P2-01', '只在验收清单上换种子；同种子两轮重复另见 G16。')
    except FileNotFoundError:
        pass
    write_csv(out / 'P0-13_headline_findings.csv', head)
    md = ['# P0-13 主要结论（每条可追溯到实验号、分子分母和图表）\n',
          f'范围：{scope}。逐方法逐目标的模板句见 `P0-13_conclusions_all.csv`（{len(df)} 条）。\n',
          '| 编号 | 结论 | 证据 | 来源 | 例外或限制 |', '|---|---|---|---|---|']
    md += [f"| {h['no']} | {h['finding']} | {h['evidence']} | {h['source']} | {h['exception_or_limit']} |" for h in head]
    md += ['', '## 局限', '', '| 局限 | 影响 | 处理 |', '|---|---|---|'] + [f'| {a} | {b} | {c} |' for a, b, c in LIMITS]
    md += ['', '## 资料来源', '', '| 类别 | 来源 | 用途 |', '|---|---|---|'] + [f'| {a} | {b} | {c} |' for a, b, c in SOURCES]
    (out / 'P0-13_结论_局限_来源.md').write_text('\n'.join(md), encoding='utf-8')
    write_csv(out / 'P0-13_limitations.csv', [dict(limitation=a, impact=b, handling=c) for a, b, c in LIMITS])
    write_csv(out / 'P0-13_sources.csv', [dict(kind=a, source=b, use=c) for a, b, c in SOURCES])
    print(len(df), 'conclusion rows;', len(head), 'headline')


LIMITS = [
    ('样本量', '主报告清单每类 10 张；CIFAR-100 每类合格样本约 5–6 张', '比例给 Wilson 区间；逐类结果只展示计数，不排名'),
    ('MNIST 阈值很高', 'U/T 很难、R 很容易，结果主要反映拒识规则', '给出校准分析、阈值重判（G15）与关闭拒识的补充 U/T'),
    ('跨范数不可比', 'L∞、L2、L0 的同号档位强度不同', '只在同一范数内比较；补充归一化 L2/√(HWC) 与像素占比'),
    ('黑盒预算', '每图每档最多 1000 次查询、60 秒；HopSkipJump 五档共用一次搜索', 'G09 报告耗尽比例；不按查询上限截断 HSJ'),
    ('SparseFool 实现差异', '按空间像素求解（原文按通道），T/R 为项目扩展', '变体单独命名，结果列为扩展槽位'),
    ('A03/A04 来源', '从组员分支移植（分支尚未合并），T/R 改用不饱和边界', '在算法说明中逐项列出差异'),
    ('计时', '批量方法为批均摊；服务器同时运行多个任务', '标注 timing_basis；耗时只用于同条件比较'),
    ('跨平台浮点', '本机与服务器 torch 版本不同，边界样本的决策可能不同', '正式结果均在服务器同一环境；案例图出图时重新预测并核对'),
    ('前端', 'F 负责的界面截图与演示不在本素材包内', '07、08 目录留空，待前端完成后补齐'),
    ('人工复核', 'G20 盲评需要真人填写', '已生成盲评表和答案键，结果待填'),
]
SOURCES = [
    ('数据', 'MNIST（LeCun、Cortes、Burges）t10k 测试集', '灰度数字测试'),
    ('数据', 'CIFAR-10 / CIFAR-100（Krizhevsky 2009）官方 python 版压缩包，MD5 校验', '彩色图像测试'),
    ('论文', 'Goodfellow et al., ICLR 2015（FGSM）', 'A01'),
    ('论文', 'Madry et al., ICLR 2018（PGD）', 'A02'),
    ('论文', 'Kurakin et al., ICLR Workshop 2017（I-FGSM / BIM）', '额外基线'),
    ('论文', 'Dong et al., CVPR 2018（MI-FGSM）', 'A03'),
    ('论文', 'Moosavi-Dezfooli et al., CVPR 2016（DeepFool）', 'A04'),
    ('论文', 'Carlini & Wagner, IEEE S&P 2017（C&W）', 'A05'),
    ('论文', 'Modas et al., CVPR 2019（SparseFool）', 'A06'),
    ('论文', 'Andriushchenko et al., ECCV 2020（Square Attack）', 'A07'),
    ('论文', 'Chen, Jordan, Wainwright, IEEE S&P 2020（HopSkipJump）', 'A08'),
    ('论文', 'Selvaraju et al., ICCV 2017（Grad-CAM）', 'G17 解释图'),
    ('代码', '本组仓库 platform_image_recognise：cifar_models、mnist_models、unified_eval、materials', '全部实验'),
    ('代码', '组员分支 feat/zxh-mi-fgsm-deepfool', 'A03、A04 移植来源'),
    ('环境', 'fiveages 服务器：Python 3.10.12、torch 2.6.0+cpu、numpy 1.26.4', '正式运行'),
]

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)

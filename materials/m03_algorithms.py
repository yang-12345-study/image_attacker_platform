"""P0-05: algorithm sheets, LaTeX two-column formula pages (4 pairs), parameter snapshots."""
import json
import subprocess
import sys
from pathlib import Path

from common import D, REPO, RUNS, ORDER, NAME, LEVELS, NORM, write_json, write_csv

sys.path.insert(0, str(REPO / 'cifar_models'))
from whitebox import cw, deepfool, gradient, sparsefool  # noqa: E402
from blackbox import A07, A08  # noqa: E402

OUT = D['03']
COMMON = r'''d(x)=\begin{cases}\arg\max_k p_k(x) & \max_k p_k(x)\ge\tau\\ -1\ (\text{拒识}) & \text{否则}\end{cases},\qquad
m_k(x)=z_k-\log\!\sum_{j\ne k}e^{z_j}-\operatorname{logit}(\tau)'''

ALGOS = {
 'A01': dict(title='FGSM', paper='Goodfellow, Shlens, Szegedy. Explaining and Harnessing Adversarial Examples. ICLR 2015（第 4 节“fast gradient sign method”公式）',
   module='cifar_models/whitebox/gradient.py（与 A02_CIFAR_local/methods.py 逐像素一致）', norm='L∞', mode='每档独立运行（fixed）',
   formula=[r"x' = \operatorname{clip}_{[0,1]}\big(x+\varepsilon\,\operatorname{sign}(\nabla_x \ell_g(x))\big)",
            r"\ell_U=\mathrm{CE}(z(x),y),\quad \ell_T=-\mathrm{CE}(z(x),t),\quad \ell_R=-\max_k\log p_k(x)"],
   symbols='ε 为 L∞ 预算（1、2、4、8、16 /255）；z 为 logits，p=softmax(z)；t=(y+1) mod K；ℓ_g 为目标 g 的待最大化目标。',
   stop='单步，无迭代。', goals='U、T 基础；R 为扩展（MinMaxProb：压低最大对数概率）。',
   diff='R 目标为项目改写；原文只有无目标形式。判分由运行器按拒识规则事后完成。'),
 'A02': dict(title='PGD', paper='Madry et al. Towards Deep Learning Models Resistant to Adversarial Attacks. ICLR 2018（第 2 节 PGD 迭代式）',
   module='cifar_models/whitebox/gradient.py', norm='L∞', mode='每档独立运行（fixed）',
   formula=[r"x^{(0)}=\operatorname{clip}_{[0,1]}(x+\delta),\ \delta\sim\mathcal U[-\varepsilon,\varepsilon]^{d}",
            r"x^{(i+1)}=\Pi_{\mathcal B_\infty(x,\varepsilon)\cap[0,1]^d}\big(x^{(i)}+\alpha\,\operatorname{sign}\nabla_x\ell_g(x^{(i)})\big),\quad \alpha=2\varepsilon/K"],
   symbols='K=10 步；Π 为逐元素裁剪到 ε 球与像素域的交集；随机起点种子 42。', stop='固定 10 步，取最后一步。',
   goals='U、T 基础；R 扩展（同 FGSM 的 ℓ_R）。', diff='步长、起点与已发布 native_best200 相同；取最后一次迭代而非最优迭代。'),
 'IFGSM': dict(title='I-FGSM（额外基线）', paper='Kurakin, Goodfellow, Bengio. Adversarial Examples in the Physical World. ICLR Workshop 2017（第 2.2 节 basic iterative method）',
   module='cifar_models/whitebox/gradient.py', norm='L∞', mode='每档独立运行（fixed）',
   formula=[r"x^{(0)}=x,\quad x^{(i+1)}=\Pi_{\mathcal B_\infty(x,\varepsilon)\cap[0,1]^d}\big(x^{(i)}+\alpha\,\operatorname{sign}\nabla_x\ell_g(x^{(i)})\big),\ \alpha=\varepsilon/K"],
   symbols='K=10。', stop='固定 10 步。', goals='U、T、R（R 为扩展）。', diff='不属于规范 8 种算法，仅作对照。'),
 'A03': dict(title='MI-FGSM', paper='Dong et al. Boosting Adversarial Attacks with Momentum. CVPR 2018（算法 1，动量累积与符号更新两式）',
   module='cifar_models/whitebox/gradient.py（按 feat/zxh-mi-fgsm-deepfool 分支移植）', norm='L∞', mode='每档独立运行（fixed）',
   formula=[r"g^{(0)}=0,\quad g^{(i+1)}=\mu\,g^{(i)}+\frac{\nabla_x\ell_g(x^{(i)})}{\lVert\nabla_x\ell_g(x^{(i)})\rVert_1}",
            r"x^{(i+1)}=\Pi_{\mathcal B_\infty(x,\varepsilon)\cap[0,1]^d}\big(x^{(i)}+\alpha\,\operatorname{sign}(g^{(i+1)})\big),\quad \alpha=\varepsilon/K"],
   symbols='μ=1.0 动量系数；K=10；L1 范数按单张图计算。', stop='固定 10 步；R 目标一旦被拒识即冻结该图；梯度 L1 ≤1e−8 时冻结（zero_gradient）。',
   goals='U、T 基础；R 扩展。', diff='逐图 L1 归一化；R 的“拒识即停”沿用组员模块。'),
 'A04': dict(title='DeepFool', paper='Moosavi-Dezfooli, Fawzi, Frossard. DeepFool: a simple and accurate method to fool deep neural networks. CVPR 2016（算法 2，多分类）',
   module='cifar_models/whitebox/deepfool.py（按组员分支移植，逐图）', norm='L2', mode='一次搜索，五档判分（threshold）',
   formula=[r"\hat l=\arg\min_{k\ne y}\frac{|f'_k|}{\lVert w'_k\rVert_2},\quad f'_k=z_k-z_y,\ w'_k=\nabla_x f'_k",
            r"x^{(i+1)}=\operatorname{clip}_{[0,1]}\Big(x^{(i)}+(1+\eta)\frac{|f'_{\hat l}|+10^{-5}}{\lVert w'_{\hat l}\rVert_2}\cdot\frac{w'_{\hat l}}{\lVert w'_{\hat l}\rVert_2}\Big)",
            r"T:\ f'=z_t-z_{\text{top}}\ (\text{top}\ne t)\ \text{或}\ m_t;\qquad R:\ f'=-m_{\text{top}}"],
   symbols='η=0.02 越界系数；最多 50 步；60 秒限时。', stop='U：top-1 改变；T：目标类被接受；R：被拒识；或达到步数/超时。',
   goals='U 基础；T、R 扩展（DeepFool-T-margin、DeepFool-R-msp）。',
   diff='U 在 top-1 改变即停，可能停在低置信度点而被拒识；T/R 的置信边界改用不饱和的 m_k。超时不保留中间点。'),
 'A05': dict(title='C&W-L2', paper='Carlini, Wagner. Towards Evaluating the Robustness of Neural Networks. IEEE S&P 2017（第 V-A 节 L2 攻击，tanh 变量替换与 f6 目标）',
   module='cifar_models/whitebox/cw.py（本组新写）', norm='L2', mode='一次搜索，五档判分（threshold）',
   formula=[r"x'=\tfrac12(\tanh w+1),\qquad \min_w\ \lVert x'-x\rVert_2^2+c\cdot\max\big(h_g(x'),-\kappa\big)",
            r"h_U=\max\big(z_y-\max_{j\ne y}z_j,\,-m_{r}\big),\qquad h_R=m_{\arg\max_k z_k}",
            r"h_T=\max\big(\max_{j\ne t}z_j-z_t,\,-m_t\big)"],
   symbols='c 每图二分 5 轮（初值 0.1，未成功则 ×10）；Adam 学习率 0.01、每轮 100 步；κ=0；r 为最强非真值类。',
   stop='保留满足目标（按精确拒识规则判定）的最小 L2 迭代点；无则无候选。', goals='U、T 基础；R 扩展（CW-L2-reject-msp）。',
   diff='在原 f6 上加接受条件 m_k≥0，使 U/T 必须越过拒识阈值。'),
 'A06': dict(title='SparseFool', paper='Modas, Moosavi-Dezfooli, Frossard. SparseFool: a few pixels make a big difference. CVPR 2019（算法 1 与 LinearSolver）',
   module='cifar_models/whitebox/sparsefool.py（本组新写，SparseFool-pixel）', norm='像素 L0', mode='一次搜索，五档判分（threshold）',
   formula=[r"x_B=x_0+\lambda\,(x_{DF}-x_0),\qquad w=\nabla_x h(x_B)",
            r"\text{LinearSolver: 按 } \lVert w_{:,u,v}\rVert_2 \text{ 从大到小逐个改动空间像素 } (u,v)",
            r"\text{直到 } w^\top(x-x_B)\ \text{越过线性化边界，再乘 } (1+\eta)"],
   symbols='λ=1.0；η=0.02；外层最多 20 轮，内层 DeepFool 50 步，候选类 10 个，60 秒限时；像素=全部通道一起计 1 个。',
   stop='候选满足目标、达到轮数或超时。', goals='U 基础；T、R 扩展（SparseFool-T-margin、-R-msp）。',
   diff='原文按单通道坐标求解；这里按空间像素计数以匹配 l0_pixel 预算。xi 已越过切平面时改用 xi 处一阶展开（plane_fallbacks）。'),
 'A07': dict(title='Square Attack', paper='Andriushchenko et al. Square Attack: a query-efficient black-box adversarial attack via random search. ECCV 2020（算法 1，L∞ 版本）',
   module='cifar_models/blackbox/A07.py（只能看到 softmax 分数，计数包装器）', norm='L∞', mode='每档独立运行（fixed）',
   formula=[r"x^{(0)}=\operatorname{clip}(x+\varepsilon\,s),\ s\in\{\pm1\}^{C\times1\times W}\ (\text{竖条初始化})",
            r"\tilde x=\text{在 } h\times h \text{ 方块内置 } x\pm\varepsilon,\ h=\operatorname{round}\big(W\sqrt{p/2^{k}}\big);\ \ \text{若 } L(\tilde x)>L(x^{(i)})\ \text{则接受}",
            r"L_U=-(p_y-\max_{j\ne y}p_j),\quad L_T=p_t-\max_{j\ne t}p_j,\quad L_R=-\max_k p_k"],
   symbols='p_init=0.8，k 随查询进度按原文表衰减；每图每档最多 1000 次查询、60 秒。', stop='目标达成（按拒识规则）、查询耗尽或步数用尽。',
   goals='U、T 基础；R 扩展（square_linf_reject_msp）。', diff='间隔使用概率而非 logit；查询按实际送入模型的图片数计，含初始化。'),
 'A08': dict(title='HopSkipJump', paper='Chen, Jordan, Wainwright. HopSkipJumpAttack: a query-efficient decision-based attack. IEEE S&P 2020（算法 2，L2 版本）',
   module='cifar_models/blackbox/A08.py（只能看到最终决策，含 −1）', norm='L2', mode='一次搜索，五档判分（threshold）',
   formula=[r"\phi(x')=\mathbf{1}[\text{目标 } g \text{ 在决策 } d(x') \text{ 上达成}]",
            r"\widehat{\nabla S}=\frac1B\sum_{b=1}^{B}\big(\phi(x_t+\delta u_b)-\bar\phi\big)u_b,\quad u_b\sim\mathrm{Unif}(\mathbb S^{d-1})",
            r"x_{t+1}=\mathrm{BinSearch}\big(x,\ x_t+\xi_t\,\widehat{\nabla S}/\lVert\widehat{\nabla S}\rVert\big),\quad \xi_t=\lVert x_t-x\rVert_2/\sqrt t\ (\text{减半回退})"],
   symbols='B=min(32√t,128)；δ=√d·θ·‖x_t−x‖；θ=γ/d的1.5次方，γ=1；初始化最多 64 次（随机噪声/混合/块噪声）；二分 16 步；20 轮；1000 次查询。',
   stop='轮数用尽、查询耗尽或步长过小。', goals='U、T 基础；R 扩展（hsja_l2_reject_decision：φ 直接读拒识决策）。',
   diff='只能看到标签与拒识，评测端事后读取的概率不参与搜索。'),
}
PAIRS = [('01_02', ['A01', 'A02']), ('03_04', ['A03', 'A04']), ('05_06', ['A05', 'A06']), ('07_08', ['A07', 'A08'])]


GREEK = {'τ': r'\tau', 'ε': r'\varepsilon', 'η': r'\eta', 'λ': r'\lambda', 'μ': r'\mu', 'κ': r'\kappa',
         'γ': r'\gamma', 'θ': r'\theta', 'δ': r'\delta', 'ξ': r'\xi', 'φ': r'\phi', 'ℓ': r'\ell',
         '√t': r'\sqrt{t}', '√d': r'\sqrt{d}', '‖': r'\|', '−': '-', '·': r'\cdot', '≤': r'\le', '≥': r'\ge',
         'Π': r'\Pi', 'L∞': r'L_\infty'}


def tex_escape(s):
    s = s.replace('&', r'\&').replace('_', r'\_').replace('%', r'\%').replace('#', r'\#')
    for k in sorted(GREEK, key=len, reverse=True):
        s = s.replace(k, '$' + GREEK[k] + '$')
    return s.replace('$$', '')


def column(code):
    a = ALGOS[code]
    eqs = '\n'.join(rf'\par\medskip\centerline{{\adjustbox{{max width=\linewidth}}{{$\displaystyle {f}$}}}}' for f in a['formula'])
    return rf'''\begin{{minipage}}[t]{{0.48\textwidth}}
{{\large\bfseries {code if code!='IFGSM' else ''} {tex_escape(a['title'])}}}\par\smallskip
{{\footnotesize 约束：{a['norm']}；{a['mode']}}}\par
{eqs}
\footnotesize
\textbf{{符号}}：{tex_escape(a['symbols'])}\par
\textbf{{终止}}：{tex_escape(a['stop'])}\par
\textbf{{目标}}：{tex_escape(a['goals'])}\par
\textbf{{出处}}：{tex_escape(a['paper'])}\par
\end{{minipage}}'''


def main():
    defaults = {'A01': gradient.PARAMS['A01'], 'A02': gradient.PARAMS['A02'], 'IFGSM': gradient.PARAMS['IFGSM'],
                'A03': gradient.PARAMS['A03'], 'A04': deepfool.PARAMS, 'A05': cw.PARAMS, 'A06': sparsefool.PARAMS,
                'A07': A07.PARAMS, 'A08': A08.PARAMS}
    used = {}
    for f in (RUNS / 'server_main' / 'results').glob('*/*/*/s1of*/settings.json'):
        s = json.loads(f.read_text(encoding='utf8'))
        used.update(s['params'])
        env = {k: s[k] for k in ('torch', 'numpy', 'python', 'platform', 'threads', 'device')}
        code_sha = s['code_sha256']
    for code in ORDER:
        norm = NORM[code]
        snap = dict(code=code, name=NAME[code], norm=norm, levels=LEVELS[norm],
                    unit={'linf': '1/255', 'l2': 'float [0,1] 像素域', 'l0_pixel': '空间像素数'}[norm],
                    defaults_min_max={k: list(v) for k, v in defaults[code].items()},
                    used_at_S5=used.get(code), seed=42, repeats=2, threads=4,
                    per_image_timeout_s=60, max_queries=1000 if code in ('A07', 'A08') else None,
                    evaluation_mode='fixed' if norm == 'linf' else 'threshold', environment=env)
        if code in ('A01', 'A02', 'IFGSM', 'A03'):
            k = 1 if code == 'A01' else 10
            snap['alpha_per_level'] = {f'S{i+1}': (2 if code == 'A02' else 1) * e / 255 / k for i, e in enumerate(LEVELS[norm])}
        write_json(OUT / 'params' / f'{code}_params.json', snap)
    write_json(OUT / 'params' / 'code_sha256.json', code_sha)
    # capability table
    cap = []
    for code in ORDER:
        a = ALGOS[code]
        cap.append(dict(code=code, name=NAME[code], norm=a['norm'], mode=a['mode'], goals=a['goals'],
                        implementation=a['module'], paper=a['paper'], differences=a['diff']))
    write_csv(OUT / 'algorithm_capability.csv', cap)
    # markdown
    md = ['# 算法说明（8 种 + I-FGSM 基线）\n',
          '共用记号：$z$ 为 logits，$p=\\mathrm{softmax}(z)$，$\\tau$ 为冻结的拒识阈值，$t=(y+1)\\bmod K$。',
          f'\n$$ {COMMON} $$\n',
          '$m_k\\ge0 \\Leftrightarrow p_k\\ge\\tau$。用 $m_k$ 而不用 $\\log p_{\\max}$，是因为置信度接近 1 时后者的梯度几乎为零。'
          'U：接受且 $d\\ne y$；T：$d=t$；R：$d=-1$。所有候选由运行器重新预测、检查预算（容差 $10^{-6}$）后判分。\n']
    for code in ORDER:
        a = ALGOS[code]
        md += [f'## {code} {a["title"]}\n', f'- 出处：{a["paper"]}', f'- 实现：`{a["module"]}`', f'- 约束与评测方式：{a["norm"]}，{a["mode"]}',
               f'- 支持目标与变体：{a["goals"]}', '- 公式：']
        md += [f'  $$ {f} $$' for f in a['formula']]
        md += [f'- 符号：{a["symbols"]}', f'- 终止条件：{a["stop"]}', f'- 与原文/原模块的差异：{a["diff"]}',
               f'- 参数快照：[params/{code}_params.json](params/{code}_params.json)\n']
    (OUT / '算法说明.md').write_text('\n'.join(md), encoding='utf-8')
    # LaTeX pair sheets
    fdir = OUT / 'formulas'
    for tag, (a, b) in PAIRS:
        tex = rf'''\documentclass[UTF8,border=8pt,varwidth=24cm]{{standalone}}
\usepackage{{ctex}}\usepackage{{amsmath,amssymb,adjustbox}}
\begin{{document}}
\begin{{minipage}}{{24cm}}
{{\small 共用：}}\[{COMMON}\]
\hrule\medskip
{column(a)}\hfill{column(b)}
\end{{minipage}}
\end{{document}}
'''
        (fdir / f'pair_{tag}.tex').write_text(tex, encoding='utf-8')
        r = subprocess.run(['xelatex', '-interaction=nonstopmode', '-halt-on-error', f'pair_{tag}.tex'],
                           cwd=fdir, capture_output=True, text=True, encoding='utf-8', errors='replace')
        if r.returncode:
            print(r.stdout[-2000:].encode('ascii','replace').decode())
            raise SystemExit(f'xelatex failed for {tag}')
        subprocess.run(['pdftocairo', '-png', '-r', '220', '-singlefile', f'pair_{tag}.pdf', f'pair_{tag}'], cwd=fdir, check=True)
        subprocess.run(['pdftocairo', '-svg', f'pair_{tag}.pdf', f'pair_{tag}.svg'], cwd=fdir, check=True)
        for ext in ('aux', 'log'):
            (fdir / f'pair_{tag}.{ext}').unlink(missing_ok=True)
    print('ok')


if __name__ == '__main__':
    main()

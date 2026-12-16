"""P0-04 (evaluation side): architecture, task sequence and data-table relation diagrams.
The Python frontend is drawn as a dashed placeholder owned by F."""
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import D, flush_assets, plt, save

INK, MUTED = '#191919', '#666666'
FILL = {'data': '#e8f1fc', 'model': '#fdeee6', 'method': '#e3f6f1', 'run': '#fff4dc', 'out': '#f0ecfc', 'ui': '#ffffff'}


def box(ax, x, y, w, h, title, lines=(), kind='run', dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', fc=FILL[kind],
                                ec='#999999' if dashed else '#7a7a7a', lw=1.2, ls='--' if dashed else '-'))
    ax.text(x + w / 2, y + h - 0.22, title, ha='center', va='top', fontsize=9.5, weight='bold', color=INK)
    for i, t in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.6 - i * 0.32, t, ha='center', va='top', fontsize=7.5, color=MUTED)


def arrow(ax, a, b, text='', dashed=False, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=11, lw=1.2, color='#555555',
                                 ls='--' if dashed else '-', connectionstyle=f'arc3,rad={rad}'))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.12, text, ha='center', va='bottom', fontsize=7, color=MUTED)


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w * 1.6)
    ax.set_ylim(0, h * 1.6)
    ax.axis('off')
    return fig, ax


def architecture():
    fig, ax = canvas(12, 6.6)
    box(ax, 0.3, 7.0, 4.2, 2.9, '数据层', ['MNIST t10k（灰度 1×28×28）', 'CIFAR-10/100 官方压缩包', '（MD5 校验）',
                                          '分层清单：联调 / 验收 / 主报告', 'PCG64(42)，样本 ID 共用'], 'data')
    box(ax, 0.3, 3.5, 4.2, 3.0, '模型层（9 套 200 轮最佳权重）', ['CNN / ResNet18-narrow / ViT-conv64', '权重 SHA-256、冻结阈值 τ',
                                                           'MNIST：补边 2 + 复制 3 通道', '（均在模型内部）', '归一化 (x−0.48)/0.25'], 'model')
    box(ax, 5.2, 6.4, 4.8, 3.5, '方法层（cifar_models）', ['whitebox：A01 A02 I-FGSM A03 A04 A05 A06', '直接调用模型与梯度',
                                                       'blackbox：A07 只见 softmax（ScoreAdapter）', 'A08 只见决策含 −1（LabelAdapter）',
                                                       '计数包装器：≤1000 次查询、60 秒'], 'method')
    box(ax, 5.2, 2.2, 4.8, 3.7, '统一运行器 unified_eval', ['逐配置：方法 × 目标 × 档位 × 2 轮', '公开重判：重新预测 + 预算检查（容差 1e−6）',
                                                        'd(x)=−1 当 max p < τ', 'U/T/R 判定、两轮比较', '4 线程、确定性算法、种子 42'], 'run')
    box(ax, 10.7, 6.4, 4.3, 3.5, '记录（每任务目录）', ['manifest / clean / records.csv', 'settings.json、result.json（代码哈希）',
                                                  'artifacts.csv、候选数组 *.npz', 'differences.csv（两轮差异）'], 'out')
    box(ax, 10.7, 2.2, 4.3, 3.7, '汇总与素材', ['unified_eval.report → summary/', 'materials/m0*.py → A02_汇报素材/',
                                             '台账、覆盖矩阵、G01–G19 图表', '案例图、热图、assets 索引'], 'out')
    box(ax, 15.6, 2.2, 3.4, 7.7, 'Python 前端（F）', ['（本次未实现，待接入）', '', '读取 records.csv', '与 *.npz 回放图片',
                                                    '按 record_id 从图表', '点回原图', '导出同一条记录'], 'ui', dashed=True)
    box(ax, 0.3, 0.2, 9.7, 1.6, 'CPU 执行位置', ['fiveages 服务器：255 逻辑 CPU，≤40 任务并行 × 4 线程，torch 2.6.0+cpu',
                                            '本机 Windows：16 核，torch 2.12，联调、噪声对照、消融、热图与绘图'], 'data')
    arrow(ax, (4.5, 8.4), (5.2, 8.4), '图像 [0,1]')
    arrow(ax, (4.5, 5.0), (5.2, 4.6), '模型 + τ')
    arrow(ax, (7.6, 6.4), (7.6, 5.9), '候选 / 查询数')
    arrow(ax, (10.0, 4.4), (10.7, 7.4), '写入')
    arrow(ax, (12.85, 6.4), (12.85, 5.9), '读取')
    arrow(ax, (15.0, 4.0), (15.6, 4.0), '', dashed=True)
    arrow(ax, (15.0, 8.0), (15.6, 8.0), '', dashed=True)
    ax.set_title('P0-04 评测系统架构（评测侧真实组件；虚线为前端待接入）', fontsize=11)
    save(fig, D['01'], 'P0-04_architecture', None, '系统架构图', 'materials/m02_diagrams.py')


def sequence():
    actors = ['launch_*.sh\n（xargs 并行）', 'unified_eval\n运行器', '模型\n（CPU）', '方法模块\n/ 适配器', '记录文件', 'report /\nmaterials']
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.axis('off')
    xs = [1 + i * 2.2 for i in range(len(actors))]
    top, bottom = 10, 0.4
    ax.set_xlim(0, xs[-1] + 1.2)
    ax.set_ylim(0, top + 1)
    for x, a in zip(xs, actors):
        ax.add_patch(FancyBboxPatch((x - 0.8, top - 0.2), 1.6, 0.9, boxstyle='round,pad=0.02', fc='#e8f1fc', ec='#7a7a7a'))
        ax.text(x, top + 0.25, a, ha='center', va='center', fontsize=8.5)
        ax.plot([x, x], [bottom, top - 0.2], color='#bbbbbb', lw=1, ls='--')
    steps = [(0, 1, '任务：数据集 × 模型 × 方法 × 分片'), (1, 2, '原图预测 → 合格样本（接受且正确）'),
             (1, 3, '对每个目标 U/T/R、每档（或一次搜索）调用'), (3, 2, '前向 / 梯度（白盒）或计数查询（黑盒）'),
             (2, 3, 'logits / 概率 / 决策'), (3, 1, '候选图（或无候选）+ 迭代、查询、停止原因'),
             (1, 2, '公开重判：重新预测，检查 [0,1] 与预算'), (1, 1, '第 2 轮重复，比较决策、成败、哈希'),
             (1, 4, 'records / clean / settings / npz / result.json'), (4, 5, '汇总、核对、绘图'),
             (5, 4, 'assets.csv 记录图与 record_id 对应')]
    y = top - 0.9
    for a, b, t in steps:
        if a == b:
            ax.annotate('', xy=(xs[a] + 0.05, y - 0.35), xytext=(xs[a] + 0.05, y),
                        arrowprops=dict(arrowstyle='-|>', connectionstyle='arc3,rad=-1.2', color='#555555'))
            ax.text(xs[a] + 0.45, y - 0.15, t, fontsize=7.5, va='center', color=MUTED)
        else:
            ax.annotate('', xy=(xs[b], y), xytext=(xs[a], y), arrowprops=dict(arrowstyle='-|>', color='#555555', lw=1.2))
            ax.text((xs[a] + xs[b]) / 2, y + 0.08, t, ha='center', va='bottom', fontsize=7.5, color=INK)
        y -= 0.82
    ax.set_title('P0-04 单个评测任务的时序（同一 run_id 只计时一次；黑盒查询含初始化）', fontsize=11)
    save(fig, D['01'], 'P0-04_sequence', None, '任务时序图', 'materials/m02_diagrams.py')


def relations():
    fig, ax = canvas(12, 6.2)
    tables = [
        (0.3, 6.0, 'manifest.csv', ['dataset, split', 'sample_id（主键）', 'label, class_name', 'rank_in_class, 清单版本'], 'data'),
        (0.3, 1.6, 'model_info.csv', ['dataset, model（主键）', 'weight_sha256, epoch', 'threshold τ, 预处理'], 'model'),
        (5.0, 6.0, 'clean.csv', ['dataset, model, sample_id', 'clean_pred, conf, decision', 'eligible'], 'data'),
        (5.0, 1.6, 'config / settings.json', ['job_id（主键）', '参数、种子、线程、环境', 'code_sha256, evaluated_ids'], 'run'),
        (9.8, 3.6, 'records.csv', ['record_id = run_id + level', 'job_id, case_id, sample_id', 'target, adv_*, 三种距离',
                                  'success, status, stop_reason', 'artifact_path, array_index'], 'run'),
        (14.6, 6.0, '*.npz 候选数组', ['ids, original, candidate', 'has_candidate', '行号 = array_index'], 'out'),
        (14.6, 3.2, 'runs.csv', ['run_id（每次真实调用一行）', 'elapsed_ms, iterations', 'queries, timeout, error'], 'out'),
        (14.6, 0.4, 'summary.csv / 台账', ['分组键 dataset·model·method', '·goal·level → M, S, ASR, CI', 'config_id（405 项）'], 'out'),
        (9.8, 0.4, 'assets.csv', ['图号 → record_id / 数据 CSV', '路径、图注、是否模拟'], 'out')]
    pos = {}
    for x, y, t, lines, kind in tables:
        h = 0.55 + 0.32 * len(lines) + 0.3
        box(ax, x, y, 4.0, h, t, lines, kind)
        pos[t] = (x, y, h)

    def edge(a, b, label):
        xa, ya, ha = pos[a]
        xb, yb, hb = pos[b]
        pa = (xa + 4.0, ya + ha / 2) if xb > xa else (xa + 2.0, ya + (ha if yb > ya else 0))
        pb = (xb, yb + hb / 2) if xb > xa else (xb + 2.0, yb + (0 if yb > ya else hb))
        arrow(ax, pa, pb, label)
    edge('manifest.csv', 'clean.csv', 'sample_id')
    edge('model_info.csv', 'config / settings.json', 'model')
    edge('clean.csv', 'records.csv', 'model + sample_id')
    edge('config / settings.json', 'records.csv', 'job_id')
    edge('records.csv', '*.npz 候选数组', 'artifact_path + array_index')
    edge('records.csv', 'runs.csv', 'run_id')
    edge('records.csv', 'summary.csv / 台账', '分组聚合')
    arrow(ax, (11.8, 3.6), (11.8, 2.35), 'record_id')
    ax.set_title('P0-04 数据表关系（同一条记录可重建图片、判分和实际成本）', fontsize=11)
    save(fig, D['01'], 'P0-04_data_relations', None, '数据表关系图', 'materials/m02_diagrams.py')


if __name__ == '__main__':
    architecture()
    sequence()
    relations()
    flush_assets('m02')

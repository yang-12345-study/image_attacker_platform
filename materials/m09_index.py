"""Merge asset registers and write the top-level index (checklist item → files → status)."""
import glob
import json

import pandas as pd

from common import D, OUT, write_csv

ITEMS = [
    ('P0-01', '任务书原文、评分点对照表、组员与分工', '00_任务与分工/', '完成；组员与角色对应、学号待小组填写'),
    ('P0-02', '3 套数据说明、类别映射、测试清单、原图拼图', '02_样本清单/', '完成'),
    ('P0-03', '3 张模型信息表、原图逐样本预测、基线总表', '01_环境与模型/model_info.csv、G01_baseline.csv；02_样本清单/clean_predictions_main100.csv', '完成'),
    ('P0-04', '系统架构图、任务时序图、数据表关系图', '01_环境与模型/P0-04_*.png', '评测侧完成；前端部分为虚线占位'),
    ('P0-05', '8 份算法说明、4 组双栏公式、8 份参数快照', '03_算法与公式/', '完成（另含 I-FGSM）'),
    ('P0-06', '360 项配置台账、3 张覆盖矩阵、拒识判分表', '04_原始结果/main100/P0-06_*；05_汇总与分析/main100/G02_覆盖矩阵/；04_原始结果/P0-06_拒识判分表.md', '完成'),
    ('P0-07', '原始记录、汇总表、日志与配置快照', '04_原始结果/main100/<数据集>/records.csv、runs.csv、clean.csv、config/；summary.csv', '完成；候选数组（npz，约 1.6 GB）在 runs_unified/server_main10/results_main10，records 的 image_path 指向其中的文件与行号'),
    ('P0-08', '每数据集开场对照图、五档图、八算法图', '06_案例图/main100/<数据集>/', '完成'),
    ('P0-09', 'U、T、R 代表案例各 1 组，失败案例各 2 组', '06_案例图/main100/<数据集>/*_case、*_failure*', '完成；无成功样本时展示真实结果'),
    ('P0-10', '强度曲线、算法对比、目标对比、类别分析、耗时和查询图', '05_汇总与分析/main100/G03–G13', '完成'),
    ('P0-11', '页面全屏图、单图结果、交互特写', '07_界面截图/', '前端部分，本次未做'),
    ('P0-12', '演示脚本、录屏、历史任务与导出样例', '08_演示/', '前端部分，本次未做'),
    ('P0-13', '结论表、局限表、资料来源表、贡献证据', '05_汇总与分析/main100/P0-13_*；00_任务与分工/', '完成；个人贡献证据待小组补充'),
    ('P1-01', '随机噪声对照、重复性报告、阈值敏感性图', 'G14、G16、G15', '完成'),
    ('P1-02', '每数据集成功与失败解释图共 6 组', '05_汇总与分析/main100/G17_解释图/', '完成（失败案例无候选时注明）'),
    ('P1-03', '逐类结果、成败重合表、异常审计表', 'P1-03_*、G18', '完成'),
    ('P2-01', '查询/迭代成本曲线、跨随机种子稳定性、误判人工复核', 'G09、G19、P2-01_随机种子稳定性/、09_来源与复核/G20_盲评/', '完成；人工盲评表待填写'),
]


def main():
    frames = [pd.read_csv(f) for f in glob.glob(str(D['09'] / 'assets_*.csv'))]
    assets = pd.concat(frames, ignore_index=True).drop_duplicates('path', keep='last') if frames else pd.DataFrame()
    if len(assets):
        assets.insert(0, 'figure_no', range(1, len(assets) + 1))
        assets.to_csv(D['09'] / 'assets.csv', index=False, encoding='utf-8-sig')
    pngs = len(glob.glob(str(OUT / '**' / '*.png'), recursive=True))
    csvs = len(glob.glob(str(OUT / '**' / '*.csv'), recursive=True))
    ov = json.loads((D['05'] / 'main100' / 'run_overview.json').read_text(encoding='utf-8')) if (D['05'] / 'main100' / 'run_overview.json').exists() else {}
    md = ['# A02 三数据集汇报素材（前端以外部分）\n',
          '按《A02 三数据集汇报素材需求单》整理。正式结果用主报告清单：每类第 1–10 张，MNIST 100、CIFAR-10 100、CIFAR-100 1,000 张。'
          '运行在 fiveages 服务器上，冻结阈值，种子 42，每个配置重复两轮。'
          '`accept40` 目录是验收清单（每类第 5–8 张，与已发布结果同一批图）上的同一套分析，用作对照。\n']
    if ov:
        md.append(f"主报告清单：{ov.get('jobs')} 个任务，规范 {ov.get('planned')} 项配置中 {ov.get('verified')} 项已验证；"
                  f"第 1 轮 {ov.get('records_r1', 0):,} 条记录，两轮差异 {ov.get('repeat_mismatches')} 条。\n")
    md += [f'共 {pngs} 张图（每张图都有同名 SVG，绘图数据见同名 CSV），{csvs} 个 CSV。图号与数据、记录 ID 的对应见 `09_来源与复核/assets.csv`。\n',
           '## 需求单逐项', '', '| 编号 | 材料 | 位置 | 状态 |', '|---|---|---|---|']
    md += [f'| {a} | {b} | {c} | {d} |' for a, b, c, d in ITEMS]
    md += ['', '## 目录', '',
           '| 目录 | 内容 |', '|---|---|',
           '| 00_任务与分工 | 任务书、需求单、统一规范、评分点对照与分工 |',
           '| 01_环境与模型 | 模型信息、原图基线 G01、训练曲线、原图概率、架构 / 时序 / 数据关系图 |',
           '| 02_样本清单 | 三级嵌套清单、清单哈希、类别映射、拼图、原图逐样本预测 |',
           '| 03_算法与公式 | 算法说明、能力表、LaTeX 双栏公式（tex/pdf/png/svg）、参数快照 JSON |',
           '| 04_原始结果 | 按清单与数据集分开的 records/runs/clean/config、summary、台账、判分表（候选数组见上） |',
           '| 05_汇总与分析 | G02–G19、P1-03、P2-01、P0-13 结论 / 局限 / 来源 |',
           '| 06_案例图 | 开场、五档、八算法、U/T/R 代表、失败与补充案例（含原始浮点数组） |',
           '| 07_界面截图、08_演示 | 前端负责（本次未做） |',
           '| 09_来源与复核 | assets 索引、与已发布记录的核对、G20 盲评表 |',
           '', '## 重新生成', '', '脚本在仓库 `materials/` 目录，依次运行：', '',
           '~~~powershell',
           'python -B m01_data_models.py',
           'python -B m02_diagrams.py',
           'python -B m03_algorithms.py',
           'python -B m05_analysis.py <结果目录> main100',
           'python -B m04_noise_ablation.py main100',
           'python -B m06_cases.py <含 npz 的结果目录> main100',
           'python -B m07_seeds.py <种子 42 结果目录> <results_seeds 目录>',
           'python -B m08_conclusions.py main100 ../unified_eval/results/no_reject/overview.csv',
           'python -B m09_index.py',
           '~~~']
    (OUT / 'README.md').write_text('\n'.join(md), encoding='utf-8')
    print(pngs, 'png', csvs, 'csv')


if __name__ == '__main__':
    main()

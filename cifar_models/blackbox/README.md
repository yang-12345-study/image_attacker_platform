# A07 Square Attack 与 A08 HopSkipJump

本模块用于在本地 CIFAR 分类器上复核两种黑盒方法。它通过现有的 `evaluate.load` 读取模型，直接使用 0 到 1 的 RGB 输入，归一化由模型完成。支持 CIFAR-10、CIFAR-100 的细类以及仓库中的 CNN、窄版 ResNet-18 和 ViT Conv64。

## 运行

在仓库的 `cifar_models` 目录下执行。依赖与 [现有模型](../README.md) 相同，单元测试无需额外数据。

~~~bash
python -m unittest -v test_models test_blackbox
python -m blackbox --dataset 10 --model cnn --checkpoint epoch200 --per-class 1
python -m blackbox --dataset 100 --model cnn --checkpoint epoch200 --per-class 1
~~~

默认使用仓库根目录或 `CIFAR_DATA` 中的官方 Python 压缩包。已有解压文件时，在上述运行命令末尾加 `--extracted /path/to/datasets`，该目录下应有对应的 `cifar-10-batches-py` 或 `cifar-100-python`。只读取经校验的测试批次和类别名。

- `--model` 可选 `cnn`、`resnet18_narrow`、`vit_conv64`。本模块默认取第 200 轮，`--checkpoint best` 切换到验证集最佳权重。
- `--per-class` 为每类抽样数。沿用仓库的 `stratified`，按照种子 42 对每个真值类别洗牌，再按类别交错取样。1、4、10 分别对应联调、验收和报告清单。
- `--threshold` 默认为联调值 0.60。最高概率严格低于阈值才拒识，拒识决策记作 -1。正式比较时应固定各模型校准后的阈值。
- 单次搜索限时 60 秒，`--max-queries` 默认为 1,000。逐张计入初始化和批量探测，查询前后检查时间。原图预测、候选复核、权重加载和文件写入不计入搜索耗时。
- 默认输出为 `runs/blackbox_数据集_模型_权重_数量`。每张原图的两次重复完成后保存一次。中断后运行原命令可续跑，配置、权重、算法代码或运行环境变化时使用新的 `--out` 目录。

## 代码与判分

| 入口 | 可见信息 | 扰动约束 | 查询策略 |
|---|---|---|---|
| [A07.run](A07.py) | ScoreAdapter 提供各类别概率 | L∞ 上限依次为 1、2、4、8、16 除以 255 | 每档独立搜索，在方形区域内修改像素，优先保留目标分数更好的候选 |
| [A08.run](A08.py) | LabelAdapter 只提供类别编号或 -1 | L₂ 上限依次为 0.25、0.50、1.00、1.50、2.00 | 先找符合目标的起点，再二分定位边界、估计方向。每个目标只搜索一次，五档共用调用编号 |

两者统一调用 `run(adapter, x, y, request)`。单图为 CPU float32，形状为 `[1,3,32,32]`。请求由 [request_for](experiment.py) 生成。返回候选、查询数、初始化查询数、迭代数、停止原因与调用编号。A08 的调用编号含 S5，表示按最大档发起一次搜索，实际判定档位以 `case_id` 为准。

原图被接受且分类正确才进入分母。U 要求模型接受任意错误类别，T 要求模型接受指定的 `(y + 1) % 类别数`，R 要求主动诱发拒识。R 是本项目的额外目标。无候选或距离超限均计失败，距离比较容差为 1e-6。达到查询上限时仍复核已保留的候选。程序异常中止，不以失败代替缺测。

## 联调结果

以下是仓库第 200 轮 CNN 在 Apple M4、CPU 4 线程上的联调记录。每类只取一张，固定种子重复两次，判定和查询数一致。两个数据集均按各自的标签表与权重加载。此表不代表全测试集性能。

| 数据集 | 原图数 | Top-1 正确 | 被接受 | 接受且正确 | 分档记录数 | 独立搜索数 |
|---|---:|---:|---:|---:|---:|---:|
| [CIFAR-10](reference/cifar10/summary.csv) | 10 | 7 | 9 | 6 | 600 | 216 |
| [CIFAR-100](reference/cifar100/summary.csv) | 100 | 57 | 54 | 43 | 6,000 | 1,548 |

[联调参考文件](reference/) 按数据集保留配置、原图判定和分档汇总。复跑还会生成下列明细。

| 文件 | 说明 |
|---|---|
| config.json、clean.csv | 固定样本 ID、模型和代码摘要、阈值、运行参数及原图判定 |
| records.csv | 每图、每目标、每档的候选与判定。未通过原图筛选的行保留原因，成功字段留空 |
| calls.csv | 每次实际调用一行。总耗时和查询总量只在此表计算 |
| summary.csv | 各轮分别汇总 S/M。距离中位数只统计成功候选，查询和耗时统计该组全部实际调用。接受正确、接受错误、拒识、超限、无候选五项加总等于合格数 |
| differences.csv | 同种子两轮的差异。忽略计时和调用编号。出现差异时返回非零退出码 |

## 方法来源

[Andriushchenko 等，Square Attack，ECCV 2020](https://arxiv.org/abs/1912.00049)
[Chen 等，HopSkipJumpAttack，IEEE S&P 2020](https://arxiv.org/abs/1904.02144)

## 同清单复核 · CIFAR-10 无目标 S3

另用团队 [native_best200](../../cifar_evaluation/native_best200/) 的 40 张 CIFAR-10 原图复核无目标 S3。CNN 取验证集最佳权重（第 177 轮），拒识阈值为 0.4624800682067871。核对模型 SHA-256、真值及合格样本 ID 后，33 张进入分母。下表取首次重复。两次重复的成败、距离和查询数一致。

| 方法 | 上限 | 成功数 | 成功率 | 查询数中位数 | 耗时中位数 | P95 耗时 |
|---|---|---:|---:|---:|---:|---:|
| A07 | L∞ ≤ 4/255 | 30 / 33 | 90.91% | 119 | 29.95 ms | 239.26 ms |
| A08 | L₂ ≤ 1.00 | 13 / 33 | 39.39% | 1,000 | 96.40 ms | 99.41 ms |

两种方法的扰动约束不同。这里使用 Apple M4 单图计时，团队原白盒实验使用另一台 CPU 和批量计时，不能据此计算跨机器的速度比。

[配置](reference/team_cifar10_s3/config.json) · [判定明细](reference/team_cifar10_s3/records.csv) · [调用明细](reference/team_cifar10_s3/calls.csv) · [两轮汇总](reference/team_cifar10_s3/summary.csv)

下面的复核代码在 `cifar_models` 下运行，读取官方压缩包。它会计算全部目标与档位，再只输出无目标 S3 的成功数。默认联调命令使用另一套权重、阈值与清单。

~~~python
import json
from collections import Counter
from pathlib import Path
import torch
from evaluate import load
from cifar import archive
from blackbox.experiment import evaluate_image

cfg = json.loads(Path('blackbox/reference/team_cifar10_s3/config.json').read_text())
torch.set_num_threads(cfg['threads'])
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
model, _, _ = load(cfg['model'], cfg['dataset'], cfg['checkpoint'])
x, y, _ = archive(cfg['dataset'])
hits = Counter()
eligible = []
for i in cfg['sample_ids']:
    clean, _, records = evaluate_image(model, x[i:i+1].float()/255, int(y[i]), i, cfg)
    if clean['eligible']:
        eligible.append(i)
        for row in records:
            if row['goal'] == 'U' and row['level'] == 'S3':
                hits[row['algorithm'], row['repeat_id']] += row['success']
assert eligible == cfg['eligible_ids']
print(len(eligible), hits)
~~~

# 统一评测：3 个数据集 × 3 个模型 × 9 种方法

结果见 [RESULTS.md](RESULTS.md)。

本目录用一个运行器、一套规则评测组内规范的 8 种算法（A01–A08）和额外的 I-FGSM 基线，覆盖 MNIST、CIFAR-10、CIFAR-100 各三套 200 轮最佳权重。所有记录格式、判分和汇总口径相同，结果放在同一张表里比较。

## 方法

| 编号 | 方法 | 权限 | 约束 | 五档上限 | 评测方式 | U | T | R |
|---|---|---|---|---|---|---|---|---|
| A01 | FGSM | 白盒 | L∞ | 1、2、4、8、16 /255 | 每档独立运行 | 基础 | 基础 | 扩展 |
| A02 | PGD | 白盒 | L∞ | 同上 | 每档独立运行 | 基础 | 基础 | 扩展 |
| — | I-FGSM | 白盒 | L∞ | 同上 | 每档独立运行 | 额外基线 | | |
| A03 | MI-FGSM | 白盒 | L∞ | 同上 | 每档独立运行 | 基础 | 基础 | 扩展 |
| A04 | DeepFool | 白盒 | L2 | 0.25、0.5、1、1.5、2 | 一次搜索，五档判分 | 基础 | 扩展 | 扩展 |
| A05 | C&W-L2 | 白盒 | L2 | 同上 | 一次搜索，五档判分 | 基础 | 基础 | 扩展 |
| A06 | SparseFool | 白盒 | L0 像素数 | 1、3、5、10、20 | 一次搜索，五档判分 | 基础 | 扩展 | 扩展 |
| A07 | Square Attack | 分数黑盒 | L∞ | 1、2、4、8、16 /255 | 每档独立运行 | 基础 | 基础 | 扩展 |
| A08 | HopSkipJump | 标签黑盒 | L2 | 0.25、0.5、1、1.5、2 | 一次搜索，五档判分 | 基础 | 基础 | 扩展 |

实现位置：A01、A02、I-FGSM、A03 在 [whitebox/gradient.py](../cifar_models/whitebox/gradient.py)，A04 在 [deepfool.py](../cifar_models/whitebox/deepfool.py)，A05、A06 见 [whitebox 说明](../cifar_models/whitebox/README.md)，A07、A08 沿用 [blackbox](../cifar_models/blackbox/README.md)。

- A01、A02、I-FGSM 与生成已发布 `cifar_evaluation` 记录的 `A02_CIFAR_local/methods.py` 逐像素一致（27 组配置核对）。
- A03、A04 按组员 `feat/zxh-mi-fgsm-deepfool` 分支的算法和默认参数移植并改为批量计算。差异：拒识相关的边界改用不饱和的 logit 写法（见 whitebox 说明），超时不保留中间点。
- A07、A08 只改了图像尺寸的硬编码以支持 28×28 灰度图，CIFAR 上的计算与原模块完全相同。黑盒模块只能通过计数包装器看到概率或最终决策，每图每次调用最多 1000 次查询、60 秒。

## 统一规则

| 项目 | 规则 |
|---|---|
| 样本 | 测试集按真值分层，每类用 PCG64(42) 洗牌后取第 5–8 张。MNIST、CIFAR-10 各 40 张，CIFAR-100 400 张，与 `native_best200` 清单一致 |
| 输入 | CIFAR 为 RGB 3×32×32，MNIST 为灰度 1×28×28（补边和复制通道在模型内部完成）。像素域 [0,1]，距离在送入模型的浮点图上计算 |
| 拒识 | 每套权重保存的阈值，最大 softmax 概率严格低于阈值时拒识（−1） |
| 分母 | 原图被接受且分类正确的样本，各模型分别筛选 |
| 目标 | U：被接受且错分；T：被接受且等于 (y+1) mod 类别数；R：被拒识 |
| 判分 | 运行器对方法返回的候选重新预测并检查距离，容差 1e−6。L0 按空间像素计，任一通道变化即计 1 个 |
| 复现 | 每个配置运行两次，比较决策、成败、候选哈希、停止原因与查询数 |
| 环境 | CPU，每任务 4 线程，`torch.use_deterministic_algorithms(True)` |

MNIST 的阈值很高：cnn 为 0.99959，resnet18_narrow 和 vit_conv64 约为 0.952（均为验证集覆盖率约 95% 处）。这使 U、T 需要以极高置信度输出错误类别才算成功，而 R 很容易达成。因此另做了一批关闭拒识的 U/T 补充评测（`--no-reject`）。比较时只在相同数据集、约束和目标下进行。不同约束的同一档位强度不等价。

## 运行

在仓库根目录执行，数据读取方式同各模型目录。

~~~powershell
$env:CIFAR_DATA = 'D:\全部作业\软件安全\大作业'
python -m unified_eval cifar10 cnn --limit 3 --out runs/unified_smoke/cifar10_cnn
python -m unified_eval cifar100 resnet18_narrow --methods A07 --shard 1/8 --out runs/u/c100_r18_A07_1
python -m unified_eval.report runs/u --published .
~~~

- 位置参数为数据集（`mnist`、`cifar10`、`cifar100`）和模型（`cnn`、`resnet18_narrow`、`vit_conv64`）。
- `--methods` 默认九种全跑，`--goals` 默认 `U,T,R`，`--shard k/K` 把合格样本均分成 K 份只跑第 k 份，`--limit` 用于联调。
- `--params` 用 JSON 覆盖参数，例如 `'{"A05": {"steps": 50}}'`。
- [launch.sh](launch.sh) 是服务器上的批量入口：126 个任务，最多 32 个并行，限定 64–191 号 CPU。
- `--no-reject` 把阈值设为 1e−12，只跑 U、T。记录中 `rejection` 为 `off`、`threshold` 留空，权重自带阈值保存在 `settings.json` 的 `checkpoint_threshold`。[launch_noreject.sh](launch_noreject.sh) 为对应的 105 个任务。

## 输出

每个任务目录有 `settings.json`、`result.json`（权重哈希、阈值、实际参数、代码哈希、环境）、`manifest.csv`、`clean.csv`、`records.csv`（每图、每档、每轮一行）、`differences.csv` 与候选数组 `*.npz`。`report` 写入 `summary/`：

| 文件 | 内容 |
|---|---|
| overview.csv | 数据集 × 方法 × 目标，合并三模型和五档 |
| by_level.csv | 再按档位拆分 |
| by_model.csv | 再按模型拆分，附成功样本距离中位数、耗时中位数、P95、查询中位数与超时数 |
| coverage.csv | 405 个配置位的完成状态 |
| clean.csv | 各模型原图正确、拒识与合格数量 |
| repeats.json | 两轮一致的记录对数 |
| published_check.json | 与已发布 FGSM、PGD、I-FGSM 记录逐条比较 |

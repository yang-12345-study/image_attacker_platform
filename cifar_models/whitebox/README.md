# A05 C&W-L2 与 A06 SparseFool

本模块补齐组内规范中的 A05、A06 两个白盒算法，接入现有六套 200 轮最佳权重。样本、阈值和判分口径与 [FGSM、I-FGSM、PGD 评测](../../cifar_evaluation/README.md) 相同，结果可以并列比较，但只能在相同约束下比较成功率。

| 编号 | 方法 | 约束 | 五档上限 | U | T | R |
|---|---|---|---|---|---|---|
| A05 | C&W-L2（Carlini & Wagner，IEEE S&P 2017） | 整图 L2 | 0.25、0.50、1.00、1.50、2.00 | 基础 | 基础 | 扩展 |
| A06 | SparseFool（Modas 等，CVPR 2019） | 修改的空间像素数 L0 | 1、3、5、10、20 | 基础 | 扩展 | 扩展 |

## 运行

单元测试在 `cifar_models` 目录执行：

~~~powershell
python -m unittest -v test_whitebox
~~~

评测统一由仓库根目录的 [unified_eval](../../unified_eval/README.md) 运行，它覆盖 MNIST、CIFAR-10、CIFAR-100 与全部 9 种方法。原先的 `python -m whitebox` 入口已删除。

## 样本与判分

- 每个数据集按真值分层，用 PCG64(42) 洗牌后取每类第 5–8 张，CIFAR-10 为 40 张、CIFAR-100 为 400 张，与 `native_best200` 的清单完全一致。
- 使用各权重保存的拒识阈值，最大 softmax 概率严格低于阈值时拒识，记为 −1。只有原图被接受且分类正确才进入分母。
- U 要求扰动后被接受且类别错误；T 要求被接受且等于 `(y+1) mod 类别数`；R 要求被拒识。
- 两种方法都是最小扰动搜索，每张图每个目标只搜索一次。公共端用同一模型重新预测最终候选，再按五档上限分别判分（`evaluation_mode=threshold`）。超出某档即该档失败，没有候选计失败。搜索耗时只记在 S1 行，不重复累加。
- 每个配置运行两次，比较决策、成败、停止原因和候选数组哈希，差异写入 `differences.csv`。

## 算法实现

**A05 C&W-L2。** 采用 tanh 变量替换保证像素在 [0,1]，用 Adam 最小化 ‖δ‖² + c·f(x+δ)，并对每张图的常数 c 做二分搜索。保留整个搜索中满足目标的最小 L2 迭代点。各图独立维护 c 和最优点，整批同时优化以节省 CPU 时间。

| 参数 | 默认值 | 范围 |
|---|---:|---|
| binary_steps | 5 | 1–20 |
| steps（每轮 Adam 步数） | 100 | 1–1000 |
| lr | 0.01 | 1e-4–1 |
| initial_const | 0.1 | 1e-4–1e4 |
| kappa | 0 | 0–50 |

f 的定义包含拒识规则。U 取 max(z_y − max_{j≠y} z_j, −m_j)，T 取 max(max_{j≠t} z_j − z_t, −m_t)，R 取 m_top。这里 m_k = z_k − logsumexp(z_{j≠k}) − logit(阈值)，m_k ≥ 0 与 p_k ≥ 阈值完全等价。用 logit 形式而不用 log p_k，是因为原图置信度接近 1 时 log p 的梯度会消失。

**A06 SparseFool。** 每轮外迭代先用 DeepFool 从当前点走到边界，取边界点 x_B = x0 + λ(x_DF − x0) 处的法向量，再由线性求解器按法向量大小逐个修改像素，直到越过该切平面，最后乘 (1+overshoot) 放大。原论文按单个通道选择坐标，本实现按空间像素同时修改 RGB 三个通道，以符合组内 L0 按像素计数的规定，变体名为 `SparseFool-pixel`。

| 参数 | 默认值 | 范围 |
|---|---:|---|
| max_iter（外迭代） | 20 | 1–100 |
| lambda_ | 1.0 | 1–5 |
| overshoot | 0.02 | 0–0.2 |
| deepfool_steps | 50 | 1–200 |
| candidates（U 的 DeepFool 候选类别数，含真值） | 10 | 2–100 |
| seconds（单图上限） | 60 | — |

与原版的两处差异：

1. 当曲率使当前点已在切平面正侧时，原版的线性求解器不会移动。本实现改用同一边界片段在当前点的一阶展开，`plane_fallbacks` 列记录触发次数。
2. T、R 为扩展变体，分别命名为 `SparseFool-pixel-T-margin` 和 `SparseFool-pixel-R-msp`。边界片段分别为目标类与最强其他类的 logit 差，以及上面的 m_top。

## 输出文件

每个 `A0x/cifar数据集/模型/` 目录包含：

| 文件 | 内容 |
|---|---|
| settings.json、result.json | 权重哈希、阈值、样本数、实际参数、代码哈希、运行环境和完成状态 |
| manifest.csv、ineligible.csv | 40 或 400 张原图清单，以及原图错分或拒识的样本 |
| records.csv | 每图、每目标、每档、每轮一行。含候选的 L∞、L2、L0、预测、决策、停止原因、迭代与前向次数 |
| summary.csv | 各配置每轮汇总：成功数、接受正确、接受错误、拒识、超限或无候选、成功样本距离中位数、耗时 |
| A0x-目标.npz | 第一轮候选。`candidate` 为 float32，`has_candidate` 标记是否有效，`original` 为原图 uint8 |
| differences.csv | 两轮不一致的样本，仅表头表示完全一致 |

# A02 图像分类模型安全测试与鲁棒性评估平台：三数据集汇报素材

本仓库收录《A02 三数据集汇报素材需求单》中除前端（P0-11、P0-12）以外的全部材料，以及生成这些材料的代码。

| 目录 | 内容 |
|---|---|
| `A02_汇报素材/` | 汇报素材包：任务与分工、环境与模型、样本清单、算法公式、原始结果、汇总分析图表（含热力图）、案例图、来源与复核。总索引见 [A02_汇报素材/README.md](A02_汇报素材/README.md) |
| `unified_eval/` | 统一评测：3 数据集 × 3 模型 × 9 种方法，U/T/R 三目标、五档预算 |
| `materials/` | 素材生成脚本 m01–m09（图表、公式、案例、结论、索引） |
| `cifar_models/` | CIFAR 模型与攻击实现：`whitebox/`（FGSM、PGD、I-FGSM、MI-FGSM、DeepFool、C&W、SparseFool）、`blackbox/`（Square Attack、HopSkipJump） |
| `mnist_models/` | MNIST 模型训练与权重 |

未上传：前端与演示（`07_界面截图`、`08_演示` 为空）、候选对抗样本数组（约 1.6 GB）。三个超过 50 MB 的逐条记录 CSV 以 `.csv.gz` 存放。

## 9 种对抗算法源码

三个数据集共用同一套实现。

| 方法 | 文件 |
|---|---|
| A01 FGSM、A02 PGD、I-FGSM、A03 MI-FGSM | [cifar_models/whitebox/gradient.py](cifar_models/whitebox/gradient.py)（同一函数 `run(code, ...)`，用参数区分） |
| A04 DeepFool | [cifar_models/whitebox/deepfool.py](cifar_models/whitebox/deepfool.py) |
| A05 C&W-L2 | [cifar_models/whitebox/cw.py](cifar_models/whitebox/cw.py) |
| A06 SparseFool | [cifar_models/whitebox/sparsefool.py](cifar_models/whitebox/sparsefool.py) |
| A07 Square Attack（分数黑盒） | [cifar_models/blackbox/A07.py](cifar_models/blackbox/A07.py) |
| A08 HopSkipJump（标签黑盒） | [cifar_models/blackbox/A08.py](cifar_models/blackbox/A08.py) |

- 共用工具：[whitebox/common.py](cifar_models/whitebox/common.py)、[blackbox/common.py](cifar_models/blackbox/common.py)。
- 统一调用入口与方法总表：[unified_eval/methods.py](unified_eval/methods.py)。
- 测试：[cifar_models/test_whitebox.py](cifar_models/test_whitebox.py)。
- 实验所用参数：`A02_汇报素材/03_算法与公式/params/`，代码哈希见同目录 `code_sha256.json`。

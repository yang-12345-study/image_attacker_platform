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

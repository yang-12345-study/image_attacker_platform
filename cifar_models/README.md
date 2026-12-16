# CIFAR 模型训练与评估

六组模型均训练 **200 个 epoch**，未使用早停。默认加载验证集准确率最高的权重，同分取最早轮次。两列测试准确率均为原图 Top-1，使用各自官方测试集的 10,000 张图片。

| 数据集 | 模型 | 训练轮数 | 最佳验证轮次 | 最佳验证准确率 | 最佳权重测试准确率 | 第 200 轮测试准确率 |
|---|---|---:|---:|---:|---:|---:|
| CIFAR-10 | CNN | 200 | 177 | 79.44% | 79.21% | 78.98% |
| CIFAR-10 | ResNet-18 窄版 | 200 | 195 | 87.54% | 86.80% | 86.67% |
| CIFAR-10 | ViT Conv64 | 200 | 122 | 84.18% | 83.09% | 83.76% |
| CIFAR-100 | CNN | 200 | 159 | 50.28% | 50.60% | 50.41% |
| CIFAR-100 | ResNet-18 窄版 | 200 | 197 | 54.38% | 54.34% | 54.14% |
| CIFAR-100 | ViT Conv64 | 200 | 197 | 54.18% | 54.89% | 54.49% |

验证集和测试集不同，因此最佳验证轮次的测试准确率有时低于第 200 轮。

## 权重与数据

- [baseline](baseline/) 存放 CNN 最佳权重，[classifiers](classifiers/) 存放窄版 ResNet-18 和带卷积嵌入的 ViT 最佳权重。原有文件名保留。
- [epoch200](epoch200/) 存放六份最后一轮权重。两个版本的 SHA-256、轮次和实测结果见 [默认记录](reference.csv) 和 [末轮记录](epoch200/reference.csv)。
- [history](history/) 保存每轮训练损失、验证准确率、历史最高值、学习率和耗时（秒）。
- 从 [CIFAR 官方站点](https://www.cs.toronto.edu/~kriz/cifar.html) 下载 Python 版 cifar-10-python.tar.gz 和 cifar-100-python.tar.gz。无需解压，放在仓库根目录或用 CIFAR_DATA 指定目录。

## 本地评估

在本目录运行。已在 Windows、Python 3.12、PyTorch 2.12.0 CPU 和 NumPy 1.26.4 下验证。单元测试无需数据集。

~~~powershell
python -m pip install -r requirements.txt
python -m unittest -v test_models
# 压缩包在其他目录时设置下一行
$env:CIFAR_DATA = "D:\datasets"
python evaluate.py
python evaluate.py --checkpoint epoch200 --output evaluation_final.csv
python evaluate.py --dataset 10 --model vit_conv64 --output vit10.csv
~~~

默认写入 evaluation.csv。输入为 RGB、NCHW、32×32、浮点值 0 到 1，模型内部完成归一化。

~~~python
import torch
from evaluate import load
from cifar import archive

x, y, labels = archive(10)
model, info, path = load("resnet18_narrow", 10)  # 第三个参数可传 "epoch200"
with torch.inference_mode():
    logits = model(x[:1].float() / 255)
print(info["epoch"], labels[logits.argmax(1).item()], labels[y[0].item()])
~~~

## CPU 复训

原训练环境为 Linux、Python 3.10、PyTorch 2.6.0+cpu 和 NumPy 1.26.4。使用 CPU 版 PyTorch。每个任务 8 线程，随机种子 42，按类别分层划分 45,000 张训练图和 5,000 张验证图。批量大小 256，每批共享随机水平翻转和反射填充裁剪。采用 AdamW 与 200 轮余弦退火。

| 架构 | 初始学习率 | 最低学习率 | 权重衰减 | 标签平滑 |
|---|---:|---:|---:|---:|
| CNN | 0.003 | 0.0004 | 0 | 0 |
| ResNet-18 窄版、ViT Conv64 | 0.002 | 0.00015 | 0.025 | 0.05 |

以下命令按顺序复训六组，也可以单独执行 python train200.py cnn 10。

~~~powershell
foreach ($model in "cnn", "resnet18_narrow", "vit_conv64") {
    foreach ($n in 10, 100) {
        python train200.py $model $n
    }
}
~~~

复训写入 runs 下独立的模型目录，保留 best.pt、epoch200.pt、history.json 和 resume.pt。相同命令会从已完成的轮次续训。发布权重保持不变。不同环境的训练结果可能有差异。

## A07 与 A08 黑盒评测

[运行说明与联调记录](blackbox/README.md) 包含 Square Attack、HopSkipJump 的五档评测、三种目标与断点续跑。可在本目录执行 `python -m unittest -v test_models test_blackbox` 检查模型和算法接口。

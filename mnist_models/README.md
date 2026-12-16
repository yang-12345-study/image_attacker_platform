# MNIST 手写数字分类

## 2026 年 12 月 16 日训练结果

三个模型各完成 200 轮。两列测试准确率均来自 Windows 本机 PyTorch 2.12.0+cpu 对官方 10,000 张测试图的复测，与服务器正确张数一致。最佳轮只按验证集选取。

| 模型 | 最佳轮 | 最佳验证准确率 | 最佳轮测试准确率 | 第 200 轮测试准确率 |
|---|---:|---:|---:|---:|
| CNN | 92 | 99.38% | [99.27%](runs/cnn/best.pt) | [99.43%](runs/cnn/epoch200.pt) |
| ResNet-18 窄版 | 138 | 99.58% | [99.63%](runs/resnet18_narrow/best.pt) | [99.63%](runs/resnet18_narrow/epoch200.pt) |
| ViT Conv64 | 138 | 99.42% | [99.35%](runs/vit_conv64/best.pt) | [99.46%](runs/vit_conv64/epoch200.pt) |

[本机复测表](runs/evaluation_local.csv) · [原始结果](runs/evaluation_local.json) · [服务器文件校验值](runs/SHA256SUMS)

权重和评估结果保存在本地 runs 子目录，当前由 Git 忽略。服务器训练目录为 srv-fiveages 上的 ~/mnist_cpu_200_20261216。

本目录针对 MNIST 从随机初始化训练 CNN、窄版 ResNet-18 和 ViT Conv64。三种网络复用同级 cifar_models 目录下的结构定义，不加载 CIFAR 权重。网页里的普通 CNN、PGD-AT 和 TRADES 保持原状。

## 数据与训练配置

从 04_原始实验工程/data/cache 读取四个压缩文件，先核对 MD5。官方训练集每个数字按种子 42 打乱，取前 500 张做验证，其余训练。训练 55,000 张，验证 5,000 张，官方测试集 10,000 张独立评估。三个模型的划分相同。

输入为黑底亮字的 28×28 单通道图，浮点值在 [0, 1]。评估时四周各补 2 像素黑边，复制为 3 通道。训练时随机平移，横纵各在 −3 到 3 像素之间，同批共享偏移，不做镜像翻转。网络保留各自的原始归一化。

每个模型使用 8 个 CPU 线程，批量 256，种子 42，AdamW 优化器和余弦退火调度，固定 200 轮，无早停。训练环境使用 PyTorch 2.6.0+cpu、NumPy 1.26.4。

| 模型 | 初始学习率 | 最低学习率 | 权重衰减 | 标签平滑 |
|---|---:|---:|---:|---:|
| cnn | 0.003 | 0.0004 | 0 | 0 |
| resnet18_narrow | 0.002 | 0.00015 | 0.025 | 0.05 |
| vit_conv64 | 0.002 | 0.00015 | 0.025 | 0.05 |

## 本地复测

在本目录用安装了 CPU 版 PyTorch 和 NumPy 的 Python 运行。评估脚本读取 runs 下三种模型各自的 best.pt 和 epoch200.pt，逐一评估完整测试集，写入 runs/evaluation_local.json。加 --preview 只评估已下载的 best.pt。

~~~powershell
python evaluate.py
~~~

加载单个模型时，load_mnist 返回的模型已包含补边与通道复制。

~~~python
from mnist_cpu import ROOT, read_data, load_mnist, torch
model, info = load_mnist(ROOT / 'runs/cnn/best.pt')
x, y = read_data('t10k')
with torch.inference_mode():
    predictions = model(x[:8].float() / 255).argmax(1)
print(predictions, y[:8])
~~~

## 训练及回收

在仓库的 mnist_models 目录运行以下命令即可训练单个模型。可以将 cnn 换成 resnet18_narrow 或 vit_conv64。训练需要 CPU 版 PyTorch。服务器独立部署时将 cifar.py、train_classifiers.py 复制到脚本同目录，将四份压缩数据放入 data 子目录。

~~~bash
python train200.py cnn
~~~

launch.sh 用于当前 Linux 服务器的三路并行训练，绑定 16–23、32–39、48–55 号逻辑 CPU。更换机器时按实际 CPU 编号调整，使用 PYTHON 环境变量指定解释器。每轮更新 resume.pt 和 history.json。重复运行可以从断点恢复。验证准确率最高的轮次记为 best.pt，同分保留最早轮次。第 200 轮另存 epoch200.pt。训练结束后在服务器评估两份权重并生成 evaluation.json。

本机 sync.py 使用已有 SSH 配置。--status 查看进度，--wait 等待全部结束后下载六份权重、逐轮历史和评估结果，校验 SHA-256 后自动运行本机评估。服务器完成后也可直接运行 python sync.py。训练进程由服务器独立运行，断开本机连接不影响训练。

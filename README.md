# RKD-t · CIFAR-10 自适应温度蒸馏

分支 `exp/adaptive-temperature-kd` 从原版 `v1.0` 开始，复用 [ANN 教师](cifar10/models/ResNet19_ann.py) 和 [LIF 学生](cifar10/models/ResNet19_snn1.py)。本实验研究同一个教师分别指导学生的每个时间步，和只指导四步平均输出，哪种方式更能抵抗图像扰动。

## 教师如何指导学生

师生看到同一张增强图像。Mixup 或 CutMix 后，取混合标签中权重最大的类别作为训练标签。先在温度 1 下计算教师给这个类别的概率 p，再按下表选择损失。每张图的四个时间步共用一个蒸馏温度。

| 教师判断 | 温度 | 单张图的损失 |
| --- | --- | --- |
| 答错 | 无 | CE |
| 答对且 p > 0.5 | 4 | 0.5 CE + 0.5 KD |
| 答对且 p ≤ 0.5 | 8 | 0.5 CE + 0.5 KD |

[训练代码](cifar10/adaptive_kd/train.py) 用四步平均 logit 计算一次 CE。KD 先将教师和学生的 logit 各除以温度，再用 softmax 转成概率，计算从教师分布到学生分布的 KL 散度并乘温度平方。最后对整批图像的损失取平均。

- `--kl-mode temporal` 将同一个教师分布分别和四步学生分布做 KL，再取四次的平均。
- `--kl-mode mean` 先平均学生四步的 logit，再计算一次 KL。

## 运行

在仓库根目录执行。实验使用 Python 3.9.21、PyTorch 2.4.1、CUDA 12.4 和双卡 DDP。为此分支单独安装 [实验依赖](cifar10/adaptive_kd/requirements.txt)。

```bash
python -m pip install -r cifar10/adaptive_kd/requirements.txt
export CIFAR10_ROOT="$PWD/data/cifar10"
export RKD_TEACHER="$PWD/weights/checkpoint_max.pth"
export CUDA_VISIBLE_DEVICES=0,1
```

准备 CIFAR-10 的 cifar-10-batches-py 目录，放到 CIFAR10_ROOT 下。其同级目录 CIFAR_10_C 中每种扰动需要一对文件，例如 gaussian_noise.npy 和 gaussian_noise_labels.npy，按严重程度 1 到 5 排列，每级 10,000 张。训练结束也会读取其中三种扰动。教师权重需自行提供，使用 CIFAR-10 ResNet19 ANN 的 checkpoint，模型参数保存在 net 字段。原实验教师干净准确率为 97.44%。

```bash
seed=100
mode=temporal
out="runs/${mode}_seed${seed}"
torchrun --standalone --nproc_per_node=2 cifar10/adaptive_kd/train.py \
  --kl-mode "$mode" --seed "$seed" --batch 128 \
  --epochs 1024 --backend cupy --out "$out"
torchrun --standalone --nproc_per_node=2 cifar10/adaptive_kd/evaluate_cifar10c.py \
  "$out/checkpoint_best.pth" --batch 128
```

将 mode 改为 mean 即可运行对照。每卡 128 张，总 batch 256，开启 AMP、Mixup 和 CutMix。SGD 初始学习率 0.1，余弦衰减，动量 0.9，权重衰减 1e-5。选择 CIFAR-10 干净测试集准确率最高的轮次。[评测脚本](cifar10/adaptive_kd/evaluate_cifar10c.py) 将干净集和 95 个扰动条件写入输出目录的 cifar10c_eval.csv，重复评测前需另存已有 CSV。

## 原实验结果

下表来自整理为统一入口之前的双卡训练记录。准确率单位为 %。两列扰动结果分别对 19 种扰动全部 5 级和仅第 5 级等权平均。

| KL 顺序 | 种子 | 干净集 | 全部 95 项 | 最高级别 19 项 |
| --- | ---: | ---: | ---: | ---: |
| 逐步计算 | 100 | 96.46 | 86.23 | 76.38 |
| 逐步计算 | 42 | 96.73 | 86.44 | 76.18 |
| 逐步计算 | 923 | 96.79 | 86.58 | 76.35 |
| 逐步计算 | 三次平均 | 96.66 | 86.42 | 76.30 |
| 先平均 logit | 100 | 96.54 | 85.82 | 75.27 |

同种子 100 下，逐步计算 KL 的干净准确率低 0.08 个百分点，全部扰动和最高级别平均准确率分别高 0.42 和 1.11 个百分点。差值按未舍入结果计算。两组都启用 T4/T8，这组对照考察的是 KL 计算顺序。

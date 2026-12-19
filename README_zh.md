# 基于 Flow Matching 的 FDS 启发式采样

[English](README.md)

本项目在两种二维合成数据分布上，对比 Euler 采样与一种受 FDS 启发、基于散度的状态修正方法。项目从头训练小型条件 Flow Matching（Conditional Flow Matching, CFM）MLP，不需要预训练权重、GPU 或外部数据集。

## 环境依赖

- Python 3.10+
- PyTorch
- NumPy
- Matplotlib

## 快速开始

在项目目录中运行默认实验：

```powershell
python .\fm_fds_experiment.py
```

默认使用 8-Gaussian 数据集，训练 3000 步，batch size 为 512，生成 2048 个样本，并比较：

- 50 步 Euler 采样；
- 50 步求解器的 FDS 启发式采样，每步使用 4 个随机候选状态；
- 250 步 Euler 采样，其速度场前向评估次数与默认 FDS 配置相同。

结果保存到 `results\`：`results.csv` 记录指标，每个数据集生成一张 PNG 图。CSV 会在每种方法完成后更新，因此中途停止时已完成的测量仍会保留。

二维速度场的散度由自动微分精确计算。FDS 还需要额外的梯度计算，因此结果分别报告速度场前向评估次数、散度 VJP 次数和耗时。前向评估次数相同不代表总计算量严格相同。

## 实验命令

### 比较不同候选数

```powershell
python .\fm_fds_experiment.py --candidate-sweep 1 4 8
```

### 扫描扰动幅度和修正时间范围

```powershell
python .\fm_fds_experiment.py --sigma-sweep 0.01 0.15 --truncation-sweep 0.5 1.0 --output fds_ablation_results
```

`--truncation-sweep` 会在 `t < T` 时执行 FDS 修正，之后的步骤使用普通 Euler 更新。扫描会为每个不同的截断预算写入对应的 Euler 前向次数匹配基线。

本扫描固定使用线性扰动尺度日程：

```text
sigma_t = sigma_max * (1 - t)
```

它不是对原论文余弦扰动日程的完整复现。

### 运行 two-moons 数据集

```powershell
python .\fm_fds_experiment.py --datasets two_moons
```

也可以一次运行两个数据集：

```powershell
python .\fm_fds_experiment.py --datasets 8gaussians two_moons
```

### 快速冒烟测试

```powershell
python .\fm_fds_experiment.py --datasets 8gaussians --train-steps 50 --steps 5 --candidates 2 --samples 128 --output smoke_results
```

### 常用参数

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--datasets` | `8gaussians` | 数据集，可选 `8gaussians`、`two_moons`，也可同时指定多个 |
| `--train-steps` | `3000` | 训练步数 |
| `--batch-size` | `512` | 训练 batch size |
| `--steps` | `50` | 采样求解器步数 |
| `--candidates` | `4` | 每步候选状态数 |
| `--sigma-max` | `0.15` | 最大扰动幅度 |
| `--truncation` | `1.0` | FDS 修正时间截断范围，取值为 0 到 1 |
| `--samples` | `2048` | 每种方法生成的样本数 |
| `--seed` | `42` | 随机种子 |
| `--output` | `results` | 结果输出目录 |

## 评价指标与 CSV 字段

- `mmd_rbf`：基于 RBF 核的最大均值差异（MMD），越低越好。
- `support_coverage`：参考样本中，被生成样本覆盖的比例。覆盖半径取参考集最近邻距离的第 95 百分位数；越高越好。
- `modes_covered`：生成样本覆盖到的目标高斯模态数，仅对 8-Gaussian 数据集报告。
- `velocity_evaluations_per_sample`：每个生成样本对应的速度场前向评估次数。
- `divergence_vjp_calls_per_batch`：每个采样 batch 的精确散度向量-雅可比积（VJP）计算次数；这是前向评估次数之外的额外计算。
- `wall_clock_seconds`：当前配置下的采样耗时。

## 范围与限制

本项目是在小型二维合成数据上的 FDS 推理时修正思路验证，不是原论文图像生成实验的复现。实验结果可能受到训练步数、随机种子、求解器步数、候选数和扰动幅度影响。

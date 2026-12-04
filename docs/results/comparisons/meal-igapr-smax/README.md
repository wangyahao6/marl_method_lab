# MEAL SMAX 上的 IGAPR 首轮试验

2026-12-04。目标是验证 Ubuntu 既有驱动能运行 MEAL GPU 训练，并在同一 VDN + SMAX 实现上打通 IGAPR 和原生持续学习对照。

## 实现与运行口径

- [MEAL](https://github.com/TTomilin/MEAL) 上游基准提交为 `ed1ce971a2af6778eae91165e4bdac8858f09596`，试验源码提交 `9e589e658c17e0550436ff71af3261163513454d`。随附的源码补丁覆盖这两个提交之间实际部署的六个文件。
- 四条分支使用 MEAL 原生 VDN 的单头 MLP（宽度 256，禁用显式任务 ID）。比较 FT、A-GEM、Online EWC 和 IGAPR；三个对照沿用 MEAL 的 VDN 实现。A-GEM 记忆容量 2048、样本数 256。Online EWC 保留 MEAL 默认正则系数和在线衰减，重要度采样长度为 101 步。
- IGAPR 使用 Top-1 两组、归一化参考差阈值 0.5、截断点 0.5、温度 1、损失系数 1。每个阶段最多尝试采集 500 条贪心轨迹，保留至多 100 条胜局。每次偏好更新对每个非空历史任务抽样 8 条完整轨迹，并按有效决策和任务等权聚合。旧任务胜率严格提升时，在固定轨迹上重评参考 Q。
- 两批试验分别在 CPU、GPU 运行，每批均使用种子 2222、同一 3v3 两任务序列 `hMM_vs_Mhm → msz_vs_hsZ`，16 个并行环境，每个 rollout 64 步，每次 rollout 更新 4 个 epoch、每 epoch 8 个 minibatch。CPU 每任务 32,768 环境步，GPU 每任务 131,072。各分支独立从同一种子开始。初始和每个阶段末用每任务固定的 32 局贪心评估，保存胜局数、局数和击杀比例。
- 两个隔离环境均为 Python 3.11.13 / JAX 0.4.25，GPU 环境使用 CUDA 11.8 用户态 wheel、cuDNN 8.9.6 和原驱动 `470.256.02`。两份依赖清单记录各自的实装版本。GPU 上验证了 JIT 梯度与卷积。XLA 提示驱动 CUDA 11.4 低于 ptxas 11.8.89，关闭并行编译，运算已通过。
- 初次尝试的 3v2 配置在 MEAL 上游 SMAX 出生位置生成时因数组形状不匹配退出，日志为 `pilot_cpu_2222.log`。后续改用对称 3v3。完整运行日志和模型保存在实验机。

## 结果

两批各四个方法均退出成功，逐个核验了两个阶段末检查点与 TensorBoard 指标。每个评估点均有 32 局。[逐阶段数据](stages.csv)保留原始胜局数、胜率、击杀比例、回报与运行编号。

| 运行 | 方法 | 任务 A 学完胜率 | 最终 A 胜率 | 最终 B 胜率 | 胜率 ACC | 胜率 BWT | 胜率 FWT |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU | FT | 90.63% | 9.38% | 0% | 4.69% | −81.25 pp | 0 pp |
| GPU | A-GEM | 100.00% | 0% | 0% | 0% | −100.00 pp | 0 pp |
| GPU | Online EWC | 90.63% | 12.50% | 0% | 6.25% | −78.13 pp | 0 pp |
| GPU | IGAPR | 90.63% | 0% | 0% | 0% | −90.63 pp | 0 pp |
| CPU | FT | 18.75% | 6.25% | 0% | 3.13% | −12.50 pp | 0 pp |
| CPU | A-GEM | 68.75% | 46.88% | 0% | 23.44% | −21.88 pp | 0 pp |
| CPU | Online EWC | 18.75% | 9.38% | 0% | 4.69% | −9.38 pp | 0 pp |
| CPU | IGAPR | 18.75% | 81.25% | 0% | 40.63% | +62.50 pp | 0 pp |

IGAPR 两批都存入 100 条 A 胜局，在 B 阶段的日志中都出现了非零偏好损失，记录点的最大值为 CPU 0.000149、GPU 0.002096。CPU 的 A 胜率从 18.75% 升到 81.25%，触发了旧参考 Q 重评。GPU 的 A 胜率下降，沿用原参考。B 在两个 IGAPR 运行中均未收集到胜局。

GPU 试验末，IGAPR 的 A 击杀比例由 95.83% 降到 4.17%，B 的击杀比例为 35.42%。四种方法在 B 均为 0/32 胜，最终击杀比例在 30.21% 到 36.46% 之间。当前结果来自一个种子、两个任务、各分支独立训练的首轮试验。CPU 与 GPU 的每任务预算不同，两批表现差异无法单独归因于平台。GPU 结果验证了运行与回放机制，也记录了该配置下明显的旧任务退化。

## 分析文件

- [运行清单](runs.csv)有 8 次终态运行，并链接各自的生效配置。用 `run_id` 关联所有表。表内配置为 MEAL 实际记录的值，SMAX 的盟军数量由顶层 `num_agents=3` 覆盖环境子配置。
- [逐阶段评估](stages.csv)有 48 行。阶段 0 是训练前，阶段 1 是学完 A，阶段 2 是学完 B。用 `win_count / episodes` 复算胜率。`kill_fraction` 是评估时平均击杀比例，和胜率都以 0–1 表示。
- [终点指标](summary.csv)含 ACC、BWT、FWT 和最终逐任务击杀比例。[训练曲线](learning_curves.csv)是每 4 次 rollout 更新记录的训练指标，`loss_cl` 在 IGAPR 中为偏好损失，在 EWC 中为参数正则。A-GEM 通过梯度投影生效，曲线中这列仍为零。
- [IGAPR 历史池记录](history.json)包含各阶段实际入池的胜局数和触发参考 Q 刷新的旧任务。GPU 组第二阶段的非零损失说明约束参与了优化。
- 组内按 `backend`、`seed` 和 `steps_per_task` 匹配。CPU 与 GPU 的训练预算分别为每任务 32,768 和 131,072 步。32 个评估回合估计的是单次策略表现，训练种子数为 1。

## 复现

检出 MEAL 上游提交 `ed1ce971a2af6778eae91165e4bdac8858f09596`，应用 [源码补丁](meal-vdn-igapr.patch)。使用 Python 3.11.13 和对应的 [CPU](requirements-cpu.lock) 或 [GPU](requirements-gpu.lock) 依赖清单。运行补丁提供的脚本，GPU 版曾在原有 470.256.02 驱动上通过。

```bash
JAX_PLATFORMS=cpu bash scripts/igapr_smax_pilot.sh 2222 32768
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false bash scripts/igapr_smax_pilot.sh 2222 131072
```

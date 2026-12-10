# LBF 五任务持续学习

任务顺序和食物位置来自 [COMAD 的 LBF 任务配置](https://github.com/yuchen2003/comad-icml26/blob/206556b0245416aaa96d8bb2a986ece0958e5efd/src/config/tasks/lbf_cont_expert.yaml)。环境沿用其[六动作移动、碰撞、联合采集和奖励规则](https://github.com/yuchen2003/comad-icml26/blob/206556b0245416aaa96d8bb2a986ece0958e5efd/src/envs/lbforaging/lbforaging/foraging/environment.py)。本协议的智能体等级均匀采样于 1、2、3，包含配置的最大等级 3。COMAD 源码里的 `randint(1, max_player_level)` 使用排他上界。

## 环境与任务

| 项目 | 设置 |
| --- | --- |
| 地图与出生 | 5×5，两个智能体在左上角 2×2 区域无放回采样 |
| 食物和强制合作 | 一个食物，等级为两名智能体的等级之和。双方必须同时在食物相邻格执行 LOAD |
| 时限与动作 | 50 步；NOOP、NORTH、SOUTH、WEST、EAST、LOAD |
| 奖励 | 成功时每个智能体获自身等级除以食物等级，团队求和为 1。其他步为 0 |
| 观测和状态 | 全图视野。每个向量 9 维，由食物和两个智能体的（行、列、等级）组成。观测将自身排在另一名智能体前，状态按智能体 ID 排序 |
| 训练预算 | 每阶段 400,000 步，总计 2,000,000 步 |

坐标使用零基（行、列）。任务之间只切换食物位置。

| 顺序 | 任务 | 坐标 |
| --- | --- | --- |
| 1 | bottom | (4, 2) |
| 2 | bottomleft | (4, 0) |
| 3 | bottomright | (4, 4) |
| 4 | right | (2, 4) |
| 5 | topright | (0, 4) |

环境注册名为 `lbf`，可通过 `env_args.task` 指定任务。LBF 使用 NumPy 和项目的 `MultiAgentEnv` 接口。

## 启动和实验记录

使用仓库现有 Python 训练环境。以下命令各启动一次指定种子的独立运行，使用 [LBF 2M 协议](../../configs/continual/action_preference/lbf/lbf_2m.json)。将 `--run-id` 设为新的运行标识。

```bash
python scripts/run.py --suite lbf --method baseline --seed 2222 --run-id lbf-ft-s2222
python scripts/run.py --suite lbf --method tkpr_cpr_simple_truncated_softplus --seed 2222 --run-id lbf-igapr-s2222
```

两种方法使用单前馈层 VDN64、按任务重新退火的 ε 和 FT TD 经验池。切换时保留网络、目标网络和优化器，清空 TD 经验池。IGAPR 使用既有的 Top-1 跨组配对、min-gap 0.5、截断 Softplus（margin 0.5）和 CPR-Simple。阶段末用该阶段策略收集成功轨迹及参考 Q，各后续阶段按历史任务采样。阶段末旧任务成功率严格超过历史最佳时，CPR-Simple 才替换该任务固定轨迹上的参考 Q。若阶段末采集未获得成功轨迹，对应历史池为空，后续偏好采样跳过该池。

每 25,000 个训练步以固定种子块贪心评价所有已见任务，每任务 32 局。阶段边界同样评价所有已见任务。ACC 为平均成功率（百分比），BWT 是旧任务相对各自训练结束时的平均变化（百分点），FWT 是新任务训练前相对初始未训练策略的平均变化（百分点）。初始模型和新任务首次训练前的附加评价用于 FWT。评价和记忆采集使用独立环境，计数仅包含训练环境步。

结果在 `runs/lbf/<run-id>/`，包含生效协议与源码快照、`evaluations.jsonl` 逐任务成功率及逐局结果、`continual_metrics.jsonl` 周期指标、`retention.json` 阶段矩阵，以及阶段检查点和 IGAPR 历史与更新记录。

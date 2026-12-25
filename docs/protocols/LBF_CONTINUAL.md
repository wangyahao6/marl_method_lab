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

支持标准 VDN64、标准 QMIX（`qmix`，固定状态输入、混合层宽度 64）和 QMIX-Attn（`qmix_attn`）。固定人数 LBF 推荐标准 VDN / QMIX；标准两骨架支持 PEAR、Value Cloning 和 ER。LBF 五个任务的智能体数量、观测及动作维度不变，因此 `--architecture padding` 代表标准固定宽度 RNN64，不额外补齐或屏蔽虚拟智能体；不支持 PIA。QMIX-Attn 复用共享 QLearner、注意力 Mixer（每智能体 9 维观测，4 头/64 维注意力，混合隐层 32）及在线/目标联合 Q 的 TD 更新。PEAR 与 ER 在同一骨架下可直接比较：

```bash
python scripts/run.py --suite lbf --architecture padding --algorithm qmix_attn --method tkpr_cpr_simple_truncated_softplus --seed 2222 --run-id lbf-attn-pear-s2222
python scripts/run.py --suite lbf --architecture padding --algorithm qmix_attn --method baseline --replay-on-switch er --seed 2222 --run-id lbf-attn-er-s2222
```

本次标准 VDN/QMIX 对照采用新版建库 PEAR、Value Cloning 和原有任务均衡 ER；PEAR 显式配置独立验证 `comparison=ge`（与 TS5 主实验一致），不修改其他旧协议的默认行为。两种偏好方法使用相同的高回报 TD 历史轨迹规则；Value Cloning 固定参考 Q、回归所有合法动作价值。

上述方法均使用逐任务重新退火的 ε，切换时保留网络、目标网络和优化器；PEAR 使用 FT TD 经验池、Top-1 跨组配对、min-gap 0.5、截断 Softplus（margin 0.5）和 CPR-Simple，每个历史任务存 100 条、采样 8 条，默认从最近 1000 条训练轨迹按回报选取，不增加采集交互。旧任务成功率验证达到协议规定的比较条件时刷新固定历史轨迹上的参考 Q。ER 使用相同 QLearner 的 TD 损失和任务均衡回放，当前任务和历史任务各占训练批次一半；可显式设置 `--er-history-episodes-per-task 100` 控制历史记忆容量。不改变旧实验实际配置。

独立终评使用未参与训练过程评估或参考更新的固定种子块（默认每任务 128 局，98101–98104，每任务偏移 100），对最终阶段保存的 Agent 贪心评估，不加载 Mixer 或优化器执行训练。结果写入原运行目录下新的 `evaluation/<timestamp>/result.json`，含逐任务成功率、逐局结果与 ACC：

```bash
python scripts/evaluate.py --run runs/lbf/lbf-attn-pear-s2222 --episodes 128
python scripts/evaluate.py --run runs/lbf/lbf-attn-er-s2222 --episodes 128
```

每 25,000 个训练步以固定种子块贪心评价所有已见任务，每任务 32 局。阶段边界同样评价所有已见任务。ACC 为平均成功率（百分比），BWT 是旧任务相对各自训练结束时的平均变化（百分点），FWT 是新任务训练前相对初始未训练策略的平均变化（百分点）。初始模型和新任务首次训练前的附加评价用于 FWT。评价和记忆采集使用独立环境，计数仅包含训练环境步。

结果在 `runs/lbf/<run-id>/`，包含生效协议与源码快照、`evaluations.jsonl` 逐任务成功率及逐局结果、`continual_metrics.jsonl` 周期指标、`retention.json` 阶段矩阵，以及阶段检查点和 IGAPR 历史与更新记录。

## MACPro 风格 LBF 与 PIN

依据 [MACPro 环境和包装](https://github.com/lilh76/MACPro/tree/950b7a259eb5fe171dcc8f3e24f5fd1448b92466/src/envs)及 [LBF 任务序列](https://github.com/lilh76/MACPro/blob/950b7a259eb5fe171dcc8f3e24f5fd1448b92466/src/config/tasks/lbf.yaml)，独立注册 lbf_macpro。5×5 全图，两人在左上 2×2 出生，等级 1 或 2，单个食物等级为二者之和。五动作始终开放，非法移动原地等待，移动后同时相邻自动采集。按 Gymma 配置限时 25 步。观测和状态各 10 维，末项分别是个人与团队得分。沿用项目 RNG 和持续学习评价；与上游 MACPro Gymma 包装一致，LBF 与 `lbf_macpro` 超时失败不返回 `episode_limit`（仅记录 `timeout`），按终态 `terminated=1` 截断自举，仅阶段预算 `max_steps` 截断保留 bootstrap。

通过 `--protocol configs/continual/action_preference/lbf/lbf_macpro_2m.json` 也可直接在 `lbf_macpro` 上使用标准 VDN / QMIX（`--architecture padding`，标准 `single_ff_rnn`）。PIN 是本项目对 LBF 的另一可选适配。共享 GRU 前分别编码自身、队友和食物，保留上一步动作及二进制身份，使用共享五动作输出。队友与食物各只有一个，分组注意力权重恒为 1。QMIX-MACPro-Attn 在两个玩家和一个食物之间做状态注意力。方法沿用项目 PEAR 或 ER。

```sh
python scripts/run.py --suite lbf --algorithm qmix_macpro_attn --architecture pin --method tkpr_cpr_simple_truncated_softplus --seed 2222 --run-id lbf-pin-pear-2222
python scripts/run.py --suite lbf --algorithm qmix_macpro_attn --architecture pin --method baseline --replay-on-switch er --seed 2222 --run-id lbf-pin-er-2222
```

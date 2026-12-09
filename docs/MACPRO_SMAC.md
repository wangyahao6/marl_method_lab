# MACPro Marines / SZ 持续学习协议

把 MACPro（*Multi-agent Continual Coordination via Progressive Task Contextualization*，TNNLS）的原版 SMAC 任务设计迁移到本仓库的 VDN64 框架。**只迁移任务与切换设计**：不移植 MACPro 的注意力 Agent、QMIX Mixer、task-contextualization head 或 probing 机制。

参考实现：<https://github.com/lilh76/MACPro>（`main`，提交 `950b7a2` 时的只读拷贝）。

## 官方任务设计（以官方代码为准）

| 组 | 顺序 | 地图 | 我方 / 敌方 | episode limit |
| --- | --- | --- | --- | --- |
| Marines | 1 | `5m_vs_6m` | 5 / 6 | 70 |
| Marines | 2 | `13m` | 13 / 13 | 150 |
| Marines | 3 | `4m` | 4 / 4 | 70 |
| Marines | 4 | `8m_vs_9m` | 8 / 9 | 70 |
| SZ | 1 | `2s1z_vs_3z` | 3 / 3 | 100 |
| SZ | 2 | `2s3z` | 5 / 5 | 120 |
| SZ | 3 | `3s5z` | 8 / 8 | 100 |
| SZ | 4 | `2s2z_vs_4s` | 4 / 4 | 100 |

- 来源：`src/config/tasks/marines.yaml`、`src/config/tasks/sz.yaml`（顺序）、`src/envs/smac/smac/env/starcraft2/maps/smac_maps.py`（阵容与 limit）、`src/config/envs/sc2.yaml`（环境参数）。
- `change_task_interval: 500000`（环境步），`t_max: -1` → 每组 4 × 500000 = 2M 环境步，**不修改训练预算**。
- 官方训练随机种子未写入仓库（`config["seed"]` 必须由命令行给出，`--seed` 无默认值）；本迁移按项目默认种子 2222/3535 运行，由 `--seed` 显式指定。
- 官方每 `test_interval=2000` 步对**所有已见任务**各跑 32 局贪心评估。本迁移保留"阶段末评估全部已见任务"的语义，阶段内周期评估沿用项目口径（每 25k 步评估当前任务、2 个固定种子 × 16 局），两种方法完全相同。

## 与官方实现的对应关系

官方 `run.py` 按任务维护 `task2args / task2runner / task2scheme / task2groups / task2preprocess / task2empty_buffer`，共享一个 `mac` 和一个 `learner`，每次切换把该任务的空 buffer 复制一份（FT）。本迁移采用同样的结构：

| 官方 | 本仓库 |
| --- | --- |
| 每任务 `EpisodeRunner` + `StarCraft2Env` | `drivers/continual/macpro_environment.py` 的 `MACProSMAC`（每任务一个实例，`map_name` 加载传统 SMAC 地图） |
| 每任务 scheme/groups/preprocess | `common.runtime.episode_spec`，每任务一份 |
| 每任务 `ReplayBuffer` | `macpro_train.make_task_buffer`，FT 下每阶段新建 |
| 共享 `mac`、`learner` | `basic_mac` + `q_learner` + VDN Mixer，同一组参数 |
| 共享 Q head 的 `6 + n_enemies` 结构（官方拆 wo_action/attack head） | 本迁移用固定输出宽度 `6 + max_enemies` + `avail_actions` 屏蔽，不拆头、不移植注意力 |
| 官方 `train_tasks` 顺序 | `macpro_protocol` 校验任务表必须等于官方顺序 |

## 智能体数量、观测与动作

**每任务真实 `n_agents`，组内固定 I/O 宽度。** 不添加虚拟智能体、不为统一 batch 改 VDN 求和。

- 观测（`MACProSMAC` / `PaddingSpec`）：保留 SMAC 原始分块顺序 `[move][enemy][ally][own]`，只把实体块补到组内最大实体数：Marines 13 我方 / 13 敌方，SZ 8 / 8。友军行按**全局 agent id 槽位**放置（自身槽位与填充槽位为 0），末尾追加敌方槽位掩码和我方槽位掩码。**不对扁平向量末尾统一补零**，因此不会发生实体块错位。
- 观测宽度：Marines `4 + 13×5 + 13×5 + 1 + 13 + 13 = 161`；SZ `4 + 8×8 + 8×8 + 4 + 8 + 8 = 152`。两组各自训练独立网络，宽度可以不同。
- 动作：传统 SMAC 为 `6 + n_enemies`，组内固定为 `6 + max_enemies`（Marines 19，SZ 14）。当前任务不存在的目标动作保留 Q 输出位置，`avail_actions` 补 0，动作选择、TD target 最大 Q 与 IGAPR 偏好损失都按 `avail_actions` 屏蔽。
- Agent id 编码：`args.agent_id_dim = max_agents`（Marines 13，SZ 8），组内固定；实际任务只拼前 `n_agents` 行 one-hot。
- RNN 隐状态：`BasicMAC` 按 batch 的实际 `n_agents` 检查/重建隐状态；不再依赖固定 `args.n_agents`。
- 全局 state：每个任务保留自己的真实宽度（VDN Mixer 不读取 state），仅要求 `mixer=vdn`。

## IGAPR 跨智能体数量

现有实现复用、不重写算法：`RankingPreference`（TKPR-K1，`min_gap=0.5`）与 `PreferenceHistory` 的胜负轨迹、参考 Q、历史抽样逻辑保持不变。

- 每个历史池 `success.th` 保存 `task` 与 `layout`（`n_agents`、`n_enemies`、`n_actions`、`obs_shape`、`episode_limit`）。采集时 Q 值与动作掩码都来自该任务自己的环境和动作空间。
- `batch_episodes(..., pool=...)` 用池记录的实际 `n_agents` 重建 `EpisodeBatch`，因此 5 智能体任务的历史轨迹可以在 13 智能体任务训练时正常展开当前策略、比较当前 Q 与参考 Q。
- 填充动作始终为 `avail_actions=0`，不进入偏好对、不进入 top-k 参考排序、不进入损失。
- `layout` 的观测/动作宽度与当前组 scheme 不一致时直接报错，不做拼接或对齐猜测。
- 历史池的参考 Q 在采集时由该任务的阶段末 Agent 贪心 rollout 记录，与官方"用本任务环境与掩码评估"的要求一致。

## 新增与修改

| 路径 | 内容 |
| --- | --- |
| `drivers/continual/macpro_maps.py` | 官方地图表（阵容、limit、种族、单位类型位）、任务序列、环境默认参数 |
| `drivers/continual/macpro_padding.py` | `PaddingSpec`：观测/动作固定宽度填充与掩码（纯 numpy） |
| `drivers/continual/macpro_environment.py` | `MACProSMAC`：传统 SMAC 地图接口，每任务独立创建与关闭 |
| `drivers/continual/macpro_protocol.py` | MACPro 协议校验（任务顺序、预算、评估、动作集与 TKPR 设置） |
| `drivers/continual/macpro_train.py` | 每任务 runner/scheme/buffer + 共享 VDN/QLearner 的训练驱动 |
| `configs/continual/macpro/{marines,sz}.json` | 两组任务序列协议；VDN-FT 与 VDN-IGAPR 共用同一文件 |
| `scripts/launchers/macpro.py`、`scripts/run.py --suite macpro` | 统一启动入口 |
| `scripts/macpro_env_check.py` | SC2 主机上的环境/填充/快速训练检查 |
| `vendor/smacv2/.../maps/smac_maps.py` | 追加 `13m`、`4m`、`2s1z_vs_3z`、`2s2z_vs_4s` 四个地图条目（已有条目不变） |
| `vendor/smacv2/.../maps/SMAC_Maps/` | 追加四个 `.SC2Map` 文件（来自 MACPro） |

通用模块的兼容性改造（不改变旧实验的 5v5 行为）：`src/controllers/basic_controller.py`（按 batch 智能体数构建输入/隐状态、固定 agent-id 宽度）、`src/learners/q_learner.py`（隐状态与日志使用 batch 实际智能体数）、`src/learners/action_set_preference.py` 与 `ranking_preference.py`（历史池按自身 `n_agents` 展开）。

## 启动

两组 × 两种方法使用同一协议文件，只有 `--method` 不同。`--dry-run` 只打印生效计划，不建运行目录。

```sh
# VDN-FT（Marines）
.venv/bin/python scripts/run.py --suite macpro --algorithm vdn_1ff --method baseline \
  --seed 2222 --run-id macpro_marines_ft_2222 \
  --protocol configs/continual/macpro/marines.json --dry-run

# VDN-IGAPR / TKPR-K1（Marines）
.venv/bin/python scripts/run.py --suite macpro --algorithm vdn_1ff --method topk_preference \
  --seed 2222 --run-id macpro_marines_igapr_2222 \
  --protocol configs/continual/macpro/marines.json --dry-run

# SZ 同法，换 --protocol configs/continual/macpro/sz.json 与 run-id
```

去掉 `--dry-run` 才会启动。两个种子按项目默认 2222、3535 分别运行；同种子的 FT 与 IGAPR 分支使用完全相同的任务序列、网络结构、步数、种子与评估设置。

每次运行记录：`transitions.jsonl`（每阶段实际 `n_agents`、`n_enemies`、`n_actions`、episode_limit）、`evaluations.jsonl`（逐任务逐阶段胜率）、`retention.json`（`win_rates`、`acc_percent`、`bwt_pp`、`fwt_pp`）、`action_set_memory/phaseXXXX/{success,failure}.th`（IGAPR 历史）、`models/phaseXXXX_<t_env>/`。

## 验证状态

- 离线（无需 SC2）：`tests/test_macpro_variable_agents.py`（填充/掩码、5 与 13 智能体 VDN 前后向、混合器、跨 roster IGAPR 历史与损失）、`tests/test_macpro_driver.py`（脚本化环境跑完整驱动：FT、IGAPR 记忆采集、跨 roster 偏好更新、ACC/BWT/FWT 记录）、`test_macpro_variable_agents.ProtocolTest`（协议校验）。
- SC2 主机：`scripts/macpro_env_check.py` 检查地图加载、reset/step、阵容、episode limit、动作掩码与索引、组内宽度一致，`--smoke-updates` 追加真实环境上的 Learner 更新。
- 未在本迁移中执行完整训练；结果状态需以实际运行产物为准。

## 风险与待确认

- 本机无 SC2 运行时，地图加载与真实环境冒烟未在当前检出执行，需在 Ubuntu 方法仓库运行 `scripts/macpro_env_check.py`。
- `8m_vs_9m` 的 `.SC2Map` 与仓库原有 SMACv2 版本字节不同（保留原文件未覆盖）；episode limit 采用 MACPro 的 70。若之后发现地图行为差异，需要按 MACPro 版本单独核对。
- 新地图需安装到 `$SC2PATH/Maps/SMAC_Maps/`（pysc2 从 SC2 运行时目录读取）；`scripts/install_macpro_maps.py` 负责把缺失文件从仓库复制过去，不覆盖已有地图。
- 官方评估是每 2000 步全任务 32 局；本迁移沿用项目固定种子评估口径（阶段内 25k 步当前任务，阶段末全部已见任务）。两种方法口径一致，但不与 MACPro 论文数值逐项可比。
- 官方代码未给默认种子；本迁移使用项目默认 2222/3535，不与 MACPro 论文种子对齐。
- 结果发布前需扩展 `scripts/experiment_index.py` 的 suite/environment 映射（当前生成器不认识 `macpro` 与传统 SMAC 地图任务表）。
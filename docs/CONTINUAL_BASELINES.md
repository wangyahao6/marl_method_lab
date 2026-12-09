# 持续学习基线：Online EWC、MAS、标准 A-GEM

2026-12-09。本页说明在现有 VDN64 + SMACv2 持续学习框架中新增的三个参数/梯度约束基线。它们只做代码、配置与离线验证，不启动正式训练，也不改变既有 IGAPR、GAC-VDN、VDN-FT、VDN-ER 的实现与结果归属。

## 1. 三种方法的核心机制

| 方法 | 机制 | 任务切换时的状态 |
| --- | --- | --- |
| **Online EWC** | 新任务 TD loss 上增加参数正则 `0.5·coef·Σ F_i(θ_i−θ*_i)² / N`；重要性用指数平均 `F_t = decay·F_{t-1} + (1−decay)·F_t^new`，参数锚点更新为刚结束任务的参数 | 保存 `importance` 与 `anchor`；第一阶段不产生历史正则 |
| **MAS** | 与 EWC 使用同一个 Q 输出敏感度估计入口，但新任务重要性先按本任务均值绝对值归一化，再做指数平均；正则项形式相同 | 保存归一化并平均后的 `importance` 与 `anchor`；第一阶段不产生历史正则 |
| **标准 A-GEM** | 正常 TD 训练；用每个已完成任务的完整 episode 记忆计算历史 TD 梯度 `g_ref`；若当前梯度 `g·g_ref < 0`，投影 `g ← g − (g·g_ref/‖g_ref‖²)·g_ref`，在优化器更新前写回 `parameter.grad` | 保存按任务分槽的完整 episode 记忆；只用于参考梯度，不混入 TD 训练批次 |

三种方法都使用现有 `q_learner` 的 TD loss、Double-Q、RMSprop/Adam、批大小、环境、任务序列、阶段预算和评价协议；差异只在损失项或梯度修正。不同时启用 action-preference 方法（`continual_method` 校验要求 `--method baseline` 或共享前缀生产端）。

## 2. 在本仓库中的实现位置

| 路径 | 职责 |
| --- | --- |
| `drivers/continual/continual_methods/config.py` | `continual_method` 字段的默认值与严格校验 |
| `drivers/continual/continual_methods/importance.py` | MEAL 风格 Q 输出敏感度估计（EWC/MAS 共用） |
| `drivers/continual/continual_methods/reg_base.py` | 参数锚点、重要性存储、正则项和状态序列化 |
| `drivers/continual/continual_methods/online_ewc.py` | Online EWC 状态更新 |
| `drivers/continual/continual_methods/mas.py` | MAS 任务归一化 + EMA 状态更新 |
| `drivers/continual/continual_methods/agem.py` | 标准全网络 A-GEM 记忆、参考梯度与投影 |
| `drivers/continual/continual_methods/episodes.py` | 完整 episode 打包/重建、FT 缓冲抽样 |
| `src/learners/q_learner.py` | 训练钩子：正则项、反传后投影、诊断、checkpoint 状态保存/恢复 |
| `drivers/continual/action_set_train.py` | 任务切换时调用 `on_task_start`/`on_task_end`，写诊断日志，处理前缀状态 |
| `drivers/continual/action_set_protocol.py` | 校验 `continual_method` 与既有方法/回放/前缀的组合边界 |
| `drivers/continual/common/prefix_spec.py` | 把实现文件与 `continual_method` 纳入共享前缀身份 |

训练循环只识别统一接口：`on_task_start`、`on_task_end`、`regularization_loss`、`after_backward`、`diagnostics`、`state_dict`、`load_state_dict`（见 `base.py`）。`QLearner` 通过 `learner.continual_method` 使用它；未设置时所有既有路径逐字节行为不变。

## 3. 与 MEAL 官方实现的对应关系

参考源码固定提交 `8e7857c76eedc44623a7bfe987235f2a9aadb626`，只读保存在 `references/meal/upstream/`：

| 本实现 | MEAL 对应 | 说明 |
| --- | --- | --- |
| `importance.py` | `algos/vdn.py` 的 `make_q_importance_fn` | 不是 `continual/ewc.py` 里的策略 Fisher；EWC 和 MAS 在 MEAL VDN 中共用该 Q 输出敏感度入口 |
| `online_ewc.py` | `continual/ewc.py` 的 `update_state`（online）与 `penalty` | 指数平均、最近任务参数锚点、`0.5·coef·ΣF(θ−θ*)²/Σmask` |
| `mas.py` | `continual/mas.py` 的 `update_state`（online） | 先按新任务均值绝对值归一化，再做 EMA；与 EWC 的状态更新有意不同 |
| `agem.py` | `continual/agem.py` 的 `agem_project`、`VDNAGEMMemory` 与 `compute_vdn_memory_gradient` | 半空间投影与 online/target Double-Q 参考梯度 |
| `agem.py` 记忆 | `continual/agem.py` 的 `sample_vdn_task_slot` 等 | MEAL 存独立 transition；本仓库因 GRU 存完整 episode |
| 日志字段 | MEAL `agem/*` 统计 | 改名 `agem_*`/`cl_*`，避免与 IGAPR preference loss 指标冲突 |

### 移植时明确采用的估计方法

重要性是 **Q 输出敏感度的平方**，不是策略 Fisher：对每个有效时间步取所有 Agent/动作的 Q 向量，计算 `0.5·ΣQ²/n_agents` 对参数梯度的平方并累加（`stride` 命中才累加，分母仍是名义 `episodes×steps`）；`normalize_importance` 再按全参数均值绝对值归一化。多 Agent 输出先聚合再求每个参数梯度的平方，和“逐 Agent 梯度平方求和”不同。非法动作不屏蔽成 −∞ 后参与范数；只跳过非真实 transition 的时间步。

## 4. 为适配 VDN 与 GRU 的必要调整

- **完整 episode 而非独立 transition**：GRU 隐状态跨时间步，A-GEM 参考梯度与 EWC/MAS 重要性都从 episode 起点展开，使用 `filled`、`terminated`、`avail_actions` 等原字段和与训练一致的掩码；不会把 padding 或 bootstrap 末步计入。
- **重要性采样来源**：MEAL 在每任务结束后用当前策略重新 rollout；这里直接用刚结束任务的 FT TD 缓冲中的完整 episode（同一策略产生的数据），避免额外环境交互和全局 RNG 扰动。默认 `importance_episodes=5`，实际可用 episode 不足时按可用数量使用。
- **A-GEM 全参数**：MEAL 会把 task-specific `q_head` 的参考梯度清零；本仓库是共享参数单头 VDN，没有任务专属头，因此约束全部共享可训练参数，不清零输出层。这也区别于现有 `drivers/continual/a2_local_gem.py` 的 **Local GEM**：Local 版本只投影 A1/A2 参数切片，本实现不是 Local GEM。
- **优化器顺序**：在 `loss.backward()` 之后、`optimizer.step()` 之前投影 `parameter.grad`；随后沿用现有 `grad_norm_clip`。MEAL 在 optax 更新前投影并另有 `max_norm=40` 投影后裁剪；本仓库不新增第二套裁剪阈值，使用既有 `grad_norm_clip`。
- **多任务参考方向**：每个历史任务按 `sample_episodes_per_task` 等量采样完整 episode 后合成一个 batch，参考梯度是这些 episode 上 TD loss 的梯度；不把历史样本加入正常 TD 训练池。

## 5. 新增超参数与默认值

协议字段（JSON）：

```json
"continual_method": {"name": "ewc"}
```

校验会补齐下列默认值，并把生效值写入运行目录的 `protocol.json` / `config.json`。

| 方法 | 参数 | 默认值 | 含义 |
| --- | --- | --- | --- |
| EWC | `coef` | `10000.0` | 正则系数（本仓库起点值，未调参；MEAL 记录的 1e11 属于其 JAX/Adam 量纲，不直接照搬） |
| EWC/MAS | `importance_mode` | `online` | `online`（EMA）／`last`／`multi`；三种方法默认只用 online |
| EWC/MAS | `importance_decay` | `0.9` | 历史重要性衰减系数 |
| EWC/MAS | `importance_episodes` | `5` | 每任务结束用于估计的 episode 数 |
| EWC/MAS | `importance_steps` | `101` | 每 episode 最多展开步数（MEAL 默认） |
| EWC/MAS | `importance_stride` | `5` | 每隔多少步累加一次梯度平方 |
| EWC/MAS | `normalize_importance` | `false` | 估计后是否按全参数均值绝对值归一化 |
| MAS | `normalize_task` | `true` | 新任务重要性进入 EMA 前按本任务均值绝对值归一化 |
| A-GEM | `memory_episodes_per_task` | `8` | 每个历史任务的完整 episode 容量 |
| A-GEM | `sample_episodes_per_task` | `2` | 每次参考梯度从每个历史任务采样的 episode 数 |

## 6. 配置文件与运行命令

三份 TS5-1M 配置由 `configs/continual/action_preference/ts5/vdn_ft_1m.json` 派生，除 `id` 与 `continual_method` 外其余字段逐项一致：A→B→C→D→E 各 1M，共 5M；VDN64 单前馈层；任务、预算、奖励、`epsilon_on_switch: per_task`、优化器、评价种子与频率全部沿用 FT 母版。

- `configs/continual/action_preference/ts5/vdn_ewc_1m.json`
- `configs/continual/action_preference/ts5/vdn_mas_1m.json`
- `configs/continual/action_preference/ts5/vdn_agem_1m.json`

启动前先 `--dry-run` 核对生效配置（不建目录、不训练）：

```sh
.venv/bin/python scripts/run.py --suite vdn_action_set --algorithm vdn_1ff --method baseline \
  --protocol configs/continual/action_preference/ts5/vdn_ewc_1m.json \
  --seed 2222 --run-id ts5_ewc_1m_2222 --dry-run
```

正式训练（本次未执行）把同一命令去掉 `--dry-run`，换唯一 `--run-id`；MAS/AGEM 替换协议路径。种子 2222、3535 各自生成独立运行。

**共享 A 阶段前缀（可选）**：在派生协议中加入 `"full_shared_prefix": true` 后，先以 `--preference-role shared-prefix` 运行一次 A 前缀，再以 `shared-branch --parent <前缀目录>` 续训。前缀运行同样执行同一 `continual_method` 的 A 阶段状态更新；`return_state.th` 内的 `continual_state` 与 `branch_restore.json` 的 `continual_state_tasks` 记录状态，分支恢复时再次严格校验。若前缀缺少该方法状态（例如复用旧前缀），恢复会显式报错，不会静默退化成普通 FT。带前缀的配置本次没有启动训练。

## 7. 日志与诊断

既有输出（`retention.json` 的逐阶段各任务胜率、`acc_percent`、`bwt_pp`、`fwt_pp`、学习曲线、独立终评）不变。新增：

- `continual_method_updates.jsonl`：每次 TD 更新的方法统计。
  - EWC/MAS：`cl_regularization_loss`、`cl_anchor_offset`、`cl_importance_mean_abs`、`cl_importance_max_abs`、`cl_tasks_seen`、`cl_weight`；第一阶段正则项不出现。
  - A-GEM：`agem_dot`、`agem_conflict`、`agem_projected`、`agem_reference_grad_norm`、`agem_grad_norm_before`、`agem_grad_norm_after`、`agem_projection_scale`、`agem_conflicts`、`agem_projections`、`agem_conflict_rate`、`agem_projection_rate`、`agem_memory_tasks`、`agem_memory_episodes`、`agem_sampled_episodes`、`agem_sampled_by_task`。
- `continual_task_updates.jsonl`：阶段开始/结束记录。EWC/MAS 含重要性统计与锚点偏移；A-GEM 含各任务记忆容量、实际 episode 数与采样分布。
- `experiment_metrics.jsonl`：新增 `Mechanism` 行（`continual_task_start` / `continual_task_end`），只写有限标量。
- 每阶段检查点 `models/phase*/continual_method.th`：重要性、锚点或 A-GEM 记忆随模型一起保存；`QLearner.load_models` 在运行选择持续学习方法时会严格恢复该文件，缺失即报错。

## 8. 已完成的测试与未验证事项

已执行（本机，无 SC2 运行时，脚本化 SMAC 环境）：

- `tests/test_continual_methods.py`：重要性估计与归一化、EWC 首任务零正则/Online EMA/惩罚梯度方向、MAS 任务归一化与 EMA、EWC 与 MAS 状态更新差异、参数/记忆状态保存恢复、`QLearner.save_models`／`load_models` 对持续学习状态的保存与严格恢复（缺失时显式报错）、A-GEM 无冲突不改梯度与冲突投影满足半空间约束。
- `tests/test_continual_smoke.py`：三种方法在现有 VDN 训练框架中完成三阶段短序列；`retention.json` 产出 ACC/BWT/FWT；诊断文件与三份阶段检查点生成；从检查点恢复方法状态；无干预 FT 基线不产生任何持续学习文件；三份 TS5-1M 配置解析出预期方法且偏好方法不能启用持续学习基线。
- `scripts/run.py --dry-run`：三份新配置与 EWC 共享前缀/分支模式均返回 0，生效 `method=baseline`、`replay_on_switch=ft`、五个阶段各 1M；原有 VDN-FT、VDN-ER、TKPR-CPR（IGAPR）配置 dry-run 仍返回 0 且不出现 `continual_method`。
- 完整离线测试集（本机无 SC2，脚本化环境）：改动后 177 项中 15 项报错，与同一 `8973a20` 干净检出的 158 项中 15 项报错逐条一致；失败均为本机运行环境差异（Torch 2.12 的 `weights_only` 默认、numpy 版本、任务精简后缺失的旧配置路径），不是本次改动引入。新增 19 项测试全部通过。

未验证 / 限制：

- 未在真实 SMACv2/SC2 环境或 Ubuntu 实验主机运行，也未启动 TS5-1M 正式训练；胜率、ACC/BWT/FWT 实际数值尚不存在。
- `coef` 等超参未调参；正式对照前应按 MEAL 原始设置与本仓库量纲确认，修改只需改协议 JSON。
- 重要性来自 FT 缓冲的近期 episode，不是 MEAL 式的新 rollout；分布与 MEAL 略有差异，已在第 4 节说明。
- A-GEM 每次更新都要对历史完整 episode 做一次 GRU 前向/反向，训练开销高于 FT；记忆容量按完整 episode 计，检查点体积随容量增长。
- 共享前缀路径只做了状态保存/恢复与校验代码，没有在真实前缀运行中验证；旧前缀不会自动获得该状态。
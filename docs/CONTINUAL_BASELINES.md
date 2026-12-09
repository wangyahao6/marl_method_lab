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

重要性是 **Q 输出敏感度的平方**，不是策略 Fisher。实现严格按 MEAL 的 episode/时间步扫描顺序：

1. 每个 episode 独立处理（批量前向可以共用，但梯度必须按 episode 分开）；
2. 每个决策时间步独立计算 `0.5·ΣQ²/n_agents` 对参数的梯度；
3. 该梯度先平方，再累加到参数重要性中；不同 episode／时间步的梯度不会在平方前平均或抵消；
4. GRU 从该 episode 起点展开到当前时间步（完整 BPTT）；
5. `t % stride == 0` 才累加，保持 MEAL 的 stride 机制；
6. `normalize_importance` 再按全参数均值绝对值归一化。

**归一化分母（明确决策）**：本适配实现使用实际参与采样的决策步数 `Σ_b min(T_b, importance_steps)`（`T_b` 为该 episode 的真实动作转移数；实际可用 episode 少于配置时按可用数计）。MEAL 的原式用固定 `max_episodes × max_steps` 作分母，那是因为 MEAL 的 scan 对每个 episode 恰好执行 `max_steps` 步；本仓库的 episode 长度由 Runner 决定且可能短于 101，若仍用固定配置分母，会把短 episode 的重要性系统性压小，并使不同 episode 长度下的估计不可比。因此**保留实际有效决策步数分母**：当所有采样 episode 都达到 `importance_steps` 且数量等于 `episodes_limit` 时，它就等于 MEAL 的 `max_episodes×max_steps`；否则按真实可用步数平均。stride 只过滤分子，所以 stride 越大估计幅度越小，这一点与 MEAL 一致。测试 `test_denominator_equals_episodes_times_steps_when_all_cover_horizon` 固定了该等价条件。多 Agent 输出先聚合再对每个参数求梯度平方。非法动作不屏蔽成 −∞ 后参与范数；最终 bootstrap 状态不是决策时间步，不参与统计。

## 4. 为适配 VDN 与 GRU 的必要调整

- **完整 episode 而非独立 transition**：GRU 隐状态跨时间步，A-GEM 参考梯度与 EWC/MAS 重要性都从 episode 起点展开，使用 `filled`、`terminated`、`avail_actions` 等原字段和与训练一致的掩码；不会把 padding 或 bootstrap 末步计入。
- **Runner filled 语义与 bootstrap 行**：`EpisodeRunner` 对 T 个动作写入 T 个决策 transition，最后执行 `batch.update(last_data, ts=T)`，因此真实 episode 有 **T+1 个 filled 状态行**，最后一行只是 bootstrap 状态（保留 obs/state/avail_actions，供第 T-1 个决策的 TD target 使用）。本实现在打包时记录真实决策长度 `T`，保留 T+1 个状态；重建变长 batch 时把每行 `t >= T` 的 `filled` 清零，避免把 bootstrap 当作新的决策转移，也避免混合长度 batch 中短 episode 的 bootstrap 行被 `filled[:, :-1]` 计入。自然终止与 `episode_limit` 截断都走同一规则，截断时 terminated 为 false，bootstrap 仍参与 target。`src/runners/episode_runner.py`、`drivers/continual/memory/episodes.py` 未改动；现有 FT/ER/IGP 走原有训练路径。
- **重要性采样来源**：MEAL 在每任务结束后用当前策略重新 rollout；这里直接用刚结束任务的 FT TD 缓冲中的完整 episode（同一策略产生的数据），避免额外环境交互和全局 RNG 扰动。默认 `importance_episodes=5`，实际可用 episode 不足时按可用数量使用。
- **A-GEM 全参数**：MEAL 会把 task-specific `q_head` 的参考梯度清零；本仓库是共享参数单头 VDN，没有任务专属头，因此约束全部共享可训练参数，不清零输出层。这也区别于现有 `drivers/continual/a2_local_gem.py` 的 **Local GEM**：Local 版本只投影 A1/A2 参数切片，本实现不是 Local GEM。
- **优化器顺序**：在 `loss.backward()` 之后、`optimizer.step()` 之前投影 `parameter.grad`；随后沿用现有 `grad_norm_clip`。MEAL 在 optax 更新前投影并另有 `max_norm=40` 投影后裁剪；本仓库不新增第二套裁剪阈值，使用既有 `grad_norm_clip`。
- **多任务参考方向**：每个非空历史任务**等量**采样 `sample_episodes_per_task` 个完整 episode 后合成一个 batch；任务中存储的 episode 少于该数时放回采样，以保持各历史任务权重相同。参考梯度是这些 episode 上 TD loss 的梯度；不把历史样本加入正常 TD 训练池。
- **A-GEM 统计窗口**：冲突率/投影率只用“有效参考梯度更新”作分母；第一阶段没有记忆时的更新不会进分母。无有效参考时两个率记录为 `null`。参考可用率用统计窗口内的更新数作分母；状态 v1 的旧 checkpoint 显式迁移，旧计数保留但新窗口从迁移时的更新数开始，不伪造缺失分母。

## 5. 新增超参数与默认值

协议字段（JSON）：

```json
"continual_method": {"name": "ewc"}
```

校验会补齐下列默认值，并把生效值写入运行目录的 `protocol.json` / `config.json`。

| 方法 | 参数 | 默认值 | 含义 |
| --- | --- | --- | --- |
| EWC | `coef` | `10000.0` | 正则系数（**未调参初始值**，不是已验证的合理系数；MEAL 记录的 1e11 属于其 JAX/Adam 量纲，不直接照搬） |
| EWC/MAS | `importance_mode` | `online` | `online`（EMA）／`last`／`multi`；三种方法默认只用 online |
| EWC/MAS | `importance_decay` | `0.9` | 历史重要性衰减系数 |
| EWC/MAS | `importance_steps` | `101` | 决策时间步上限，索引 0 至 100 |
| EWC/MAS | `importance_episodes` | `5` | 每任务结束用于估计的 episode 数 |
| EWC/MAS | `importance_stride` | `5` | 每隔多少步累加一次梯度平方 |
| EWC/MAS | `normalize_importance` | `false` | 估计后是否按全参数均值绝对值归一化 |
| MAS | `normalize_task` | `true` | 新任务重要性进入 EMA 前按本任务均值绝对值归一化 |
| A-GEM | `memory_episodes_per_task` | `8` | 每个历史任务的完整 episode 容量 |
| A-GEM | `sample_episodes_per_task` | `2` | 每次参考梯度从每个历史任务采样的 episode 数 |

## 6. 配置文件与运行命令

提供两套预算版本，均由同预算的 VDN-FT 母版派生，除 `id` 与 `continual_method` 外其余字段逐项一致；A→B→C→D→E 五阶段，每阶段预算见目录：

- **TS5-1M**（每阶段 1M，共 5M），母版 `vdn_ft_1m.json`：
  - `configs/continual/action_preference/ts5/vdn_ewc_1m.json`
  - `configs/continual/action_preference/ts5/vdn_mas_1m.json`
  - `configs/continual/action_preference/ts5/vdn_agem_1m.json`
- **TS5-0.5M**（每阶段 500k，共 2.5M），母版 `vdn_ft_0p5m.json`：
  - `configs/continual/action_preference/ts5/vdn_ewc_0p5m.json`
  - `configs/continual/action_preference/ts5/vdn_mas_0p5m.json`
  - `configs/continual/action_preference/ts5/vdn_agem_0p5m.json`

两套版本沿用母版的任务序列、奖励、`epsilon_on_switch: per_task`、优化器、评价种子与频率；预算差异只来自阶段步数。

启动前先 `--dry-run` 核对生效配置（不建目录、不训练）：

```sh
.venv/bin/python scripts/run.py --suite vdn_action_set --algorithm vdn_1ff --method baseline \
  --protocol configs/continual/action_preference/ts5/vdn_ewc_1m.json \
  --seed 2222 --run-id ts5_ewc_1m_2222 --dry-run

# TS5-0.5M 版本
.venv/bin/python scripts/run.py --suite vdn_action_set --algorithm vdn_1ff --method baseline \
  --protocol configs/continual/action_preference/ts5/vdn_ewc_0p5m.json \
  --seed 2222 --run-id ts5_ewc_0p5m_2222 --dry-run
```

正式训练（本次未执行）把同一命令去掉 `--dry-run`，换唯一 `--run-id`；MAS/AGEM 与 0.5M 版本替换协议路径。种子 2222、3535 各自生成独立运行。

**共享 A 阶段前缀（可选）**：在派生协议中加入 `"full_shared_prefix": true` 后，先以 `--preference-role shared-prefix` 运行一次 A 前缀，再以 `shared-branch --parent <前缀目录>` 续训。前缀运行同样执行同一 `continual_method` 的 A 阶段状态更新；`return_state.th` 内的 `continual_state` 与 `branch_restore.json` 的 `continual_state_tasks` 记录状态，分支恢复时再次严格校验。若前缀缺少该方法状态（例如复用旧前缀），恢复会显式报错，不会静默退化成普通 FT。该路径已用脚本化环境对 EWC 与 A-GEM 做 prefix→branch 端到端验证；真实 SC2 前缀与正式训练未启动。

## 7. 定点修复记录（2026-12-09）

针对首版实现的问题做了以下定点修复（算法结构与配置字段不变）：

1. **重要性估计改为逐 episode/逐时间步平方累积**：旧实现先对 batch 内各 episode 的梯度求平均再平方，梯度方向相反时会在平方前抵消；现在每个 episode 的每个决策时间步单独求梯度、先平方后累加，与 MEAL 的 scan 顺序一致。归一化分母改为实际参与采样的决策步数 `Σ_b min(T_b, importance_steps)`，stride 只过滤分子。
2. **真实 Runner 的 filled 语义**：确认 `EpisodeRunner` 对 T 个动作写入 T+1 个 filled 状态行（最后一行为 `last_data` 写入的 bootstrap）。打包时记录真实决策长度 T 并保留 T+1 个状态；重建变长 batch 时把每行 `t >= T` 的 filled 清零，避免 bootstrap/短 episode 行被当作决策转移。
3. **重要性时间步范围**：只统计决策时间步 0..T-1；`importance_steps=101` 表示索引 0..100；bootstrap 不参与。
4. **A-GEM 采样 RNG**：`memory_rng.bit_generator.state` 纳入方法状态保存/恢复，续训后的历史 episode 采样序列与保存前一致。
5. **比例诊断**：每次更新记录 `cl_td_loss` 与正则损失/TD Loss 的比值（当前字段名 `cl_reg_td_loss_ratio`；最初版本曾用 `cl_reg_td_ratio`，最终审计时更名），用于后续判断 `coef=10000` 是否需要调整；该值仍未调参。
6. **测试**：新增真实 Runner 语义、变长/截断 episode、A-GEM 无虚假转移、重要性不统计 bootstrap、逐 episode 参考计算、RNG 复现等测试。

### 2026-12-09 最终工程审计修复

1. **A-GEM 统计口径**：拆分为 `total_updates`、`reference_updates`、`valid_reference_updates`、`zero_reference_updates`、`conflicts`、`projections`、`fallbacks` 与统计窗口起点；冲突率/投影率以有效参考更新为分母，无有效参考时输出 `None`；参考可用率用窗口内更新数作分母。v1 checkpoint 显式迁移：保留旧计数记录，但新窗口从迁移时的更新数开始，不构造缺失分母。
2. **A-GEM 投影数值稳定性**：点积、参考平方范数与投影系数全部用 float64；显式拒绝非有限梯度；零参考方向不伪造投影；极小非零参考方向在 float64 中完成投影；投影后重算点积，float32 回写仍不满足半空间约束时做一次 float64 修正，仍失败则安全回退为未投影梯度并记录 `agem_fallback`；只有实际执行且满足约束才计入 `projections`；校验 current/reference 参数数量、形状与设备一致。
3. **A-GEM 均衡采样**：每个非空历史任务等量采样；任务存储不足 `sample_episodes_per_task` 时放回采样，避免新任务因样本少而 underrepresented。RNG 状态继续随 checkpoint 保存/恢复。
4. **诊断命名与口径**：`cl_reg_td_ratio` 更名为 `cl_reg_td_loss_ratio`（损失比）；新增 `cl_phase`/`cl_task`；文档明确损失比不等于梯度贡献，不能据此判断正则项主导更新。仓库内没有旧字段读取脚本。
5. **重要性计算量**：默认配置（5 episodes、101 步、stride 5）实际是每 episode 21 个 strided 决策步，共 **105 次 `autograd.grad`**（不是 505 次）；`importance_steps` 仍表示决策索引 0–100。文档与本页已同步修正。
6. **保护边界**：`continual_method` 校验限制为共享 VDN Agent（`vdn`/`vdn_1ff`/`vdn_1ff_128`），避免把仅约束 Agent 参数的方法误用于 QMIX 等含 Mixer 参数的算法；EWC/MAS 状态加载后在首次使用前校验参数名集合。
7. **shared-prefix**：用脚本化环境对 EWC 与 A-GEM 做了 prefix→branch 端到端运行，验证 `return_state.th` 中的 `continual_state`、分支恢复、后续任务状态与最终 checkpoint；真实 SC2 前缀仍未运行（见第 9 节）。

## 8. 日志与诊断

既有输出（`retention.json` 的逐阶段各任务胜率、`acc_percent`、`bwt_pp`、`fwt_pp`、学习曲线、独立终评）不变。新增：

- `continual_method_updates.jsonl`：每次 TD 更新的方法统计。
  - EWC/MAS：`cl_regularization_loss`、`cl_td_loss`、`cl_reg_td_loss_ratio`（**损失比**，不是梯度范数比；只用于判断系数量级，不能据此宣称正则项主导参数更新）、`cl_anchor_offset`、`cl_importance_mean_abs`、`cl_importance_max_abs`、`cl_tasks_seen`、`cl_weight`、`cl_phase`、`cl_task`；第一阶段正则项与损失比不出现。
  - A-GEM：`agem_dot`、`agem_dot_after`、`agem_conflict`、`agem_projected`、`agem_fallback`、`agem_zero_reference`、`agem_projection_scale`、`agem_projection_residual`、`agem_reference_grad_norm`、`agem_grad_norm_before`、`agem_grad_norm_after`、`agem_total_updates`、`agem_reference_updates`、`agem_valid_reference_updates`、`agem_zero_reference_updates`、`agem_conflicts`、`agem_projections`、`agem_fallbacks`、`agem_conflict_rate`、`agem_projection_rate`、`agem_reference_available_rate`、`agem_stats_window_started_after_update`、`agem_memory_tasks`、`agem_memory_episodes`、`agem_sampled_episodes`、`agem_sampled_by_task`、`agem_phase`、`agem_task`。无有效参考梯度时，冲突率与投影率为 `null`。
- `continual_task_updates.jsonl`：阶段开始/结束记录。EWC/MAS 含重要性统计与锚点偏移；A-GEM 含各任务记忆容量、实际 episode 数与采样分布。
- `experiment_metrics.jsonl`：新增 `Mechanism` 行（`continual_task_start` / `continual_task_end`），只写有限标量。
- 每阶段检查点 `models/phase*/continual_method.th`：重要性、锚点或 A-GEM 记忆随模型一起保存；A-GEM 还保存 `memory_rng.bit_generator.state`，续训时历史 episode 采样序列与保存前一致。`QLearner.load_models` 在运行选择持续学习方法时会严格恢复该文件，缺失即报错。

## 9. 已完成的测试与未验证事项

已执行（本机，无 SC2 运行时，脚本化 SMAC 环境）：

- `tests/test_continual_methods.py`：逐 episode/逐时间步平方累积与独立参考计算一致、批量平均实现对比（两 episode 梯度方向相反时旧实现明显偏小）、真实决策步数分母与 stride/步数上限、默认配置 105 次梯度调用与变长/截断计数、Q 损失手工核对、EWC/MAS 多任务 EMA 与锚点、真实 Runner 语义（T+1 状态、bootstrap filled、混合长度掩码、episode_limit 截断、A-GEM TD loss 不重复计 bootstrap、重要性不统计 bootstrap）、A-GEM 参考 loss 与 QLearner Double-Q 目标公式一致、target 网络不参与参考梯度、A-GEM 正常冲突/无冲突/零参考/极小非零参考/极端数值/结构不一致/非有限输入、100 次无记忆更新不稀释冲突率、均衡采样、计数器与 v1 迁移、RNG 复现、严格检查点恢复。
- `tests/test_continual_smoke.py`：直接用真实 `EpisodeRunner` 与脚本化环境验证 T+1 状态/bootstrap filled 与打包/重建一致性（含自然终止与 episode_limit 截断两种 episode）；三种方法在现有 VDN 训练框架中完成三阶段短序列；`retention.json` 产出 ACC/BWT/FWT；诊断文件（含 `cl_td_loss`/`cl_reg_td_loss_ratio`、A-GEM 首阶段冲突率为 `null`）与阶段检查点生成；从检查点恢复方法状态；无干预 FT 基线不产生任何持续学习文件；三份 TS5-1M 配置解析出预期方法、偏好方法与非 VDN 算法不能启用持续学习基线；EWC 与 A-GEM 的 shared-prefix→branch 脚本化端到端运行验证状态传递。
- `scripts/run.py --dry-run`：三份新配置返回 0，生效 `method=baseline`、`replay_on_switch=ft`、五个阶段各 1M；原有 VDN-FT、VDN-ER、TKPR-CPR（IGAPR）配置 dry-run 仍返回 0 且不出现 `continual_method`。
- 完整离线测试集（本机无 SC2，脚本化环境）：改动后 212 项中 15 项报错，与同一 `8973a20` 干净检出的 158 项中 15 项报错逐条一致；失败均为本机运行环境差异（Torch 2.12 的 `weights_only` 默认、numpy 版本、任务精简后缺失的旧配置路径），不是本次改动引入。新增 54 项测试全部通过。

未验证 / 限制：

- 未在真实 SMACv2/SC2 环境或 Ubuntu 实验主机运行，也未启动 TS5-1M 正式训练；胜率、ACC/BWT/FWT 实际数值尚不存在。
- `coef` 等超参未调参（10000 仅为未调参初始值）；正式对照前应按 MEAL 原始设置与本仓库量纲确认，修改只需改协议 JSON。
- 重要性来自 FT 缓冲的近期 episode，不是 MEAL 式的新 rollout；分布与 MEAL 略有差异，已在第 4 节说明。
- 逐 episode/逐时间步求梯度平方的默认调用次数为 `episodes × ceil(importance_steps / stride)`：5 × 21 = **105** 次 `autograd.grad`（不是 505），且只在任务结束时执行；实际 episode 短于 101 步或可用 episode 少于 5 时会更少。
- A-GEM 每次更新都要对历史完整 episode 做一次 GRU 前向/反向，训练开销高于 FT；记忆容量按完整 episode 计，检查点体积随容量增长。
- 共享前缀路径已在脚本化环境对 EWC/A-GEM 做 prefix→branch 端到端测试，但未在真实 SC2/Ubuntu 前缀运行中验证；旧前缀不含该方法状态时会显式报错。
- A-GEM 非有限梯度会被显式拒绝并中止当前更新（不静默跳过）；任务存储不足时按任务均衡放回采样，因此参考 batch 中同一 episode 可能重复出现。
- 统计窗口迁移只处理 v1→v2 的旧 A-GEM 状态；更早或损坏的 checkpoint 仍会明确报错。
- 损失比 `cl_reg_td_loss_ratio` 只反映损失量级，没有实现低频梯度范数比诊断；不能据此宣称正则项主导更新。
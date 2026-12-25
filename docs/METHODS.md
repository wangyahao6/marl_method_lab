# 方法与实现范围

[持续学习组合配置与参考更新规则](../configs/continual/components/README.md)

## 标准 Agent

VDN 与 QMIX 共用 [SingleFFRNNAgent](../src/modules/agents/single_ff_rnn_agent.py)，注册键为 `single_ff_rnn`。输入依次经过 Linear(64)、ReLU、GRUCell(64) 和动作 Q 输出层。单前馈层指 GRU 前只有一个 Linear。各实验独立训练权重。

| 预设 | Mixer | Mixer 隐藏宽度 |
| --- | --- | --- |
| `vdn` | VDN 求和 | 无 |
| `qmix` | QMixer | 64 |
| `qmix_h32` | QMixer | 32 |
| `qmix_population` | PopulationQMixer（变人数序列） | 64 |
| `qmix_padded`、`qmix_attn` | PaddedQMixer、AttentionQMixer | 32 |

表中为当前主线 YAML。新变人数序列显式使用 `qmix_population`；历史序列的 `qmix` 仍由驱动兼容为 PopulationQMixer。`vdn_1ff` 和 `qmix_1ff` 仅作为兼容选择器，分别解析为 `vdn` 与 `qmix_h32`，不再单独保留 YAML。显式选择 PIA 时使用独立的实体编码 Agent。复现旧实验时以原提交和保存的配置为准，包含旧门控权重、双前馈层或 128 维的检查点不能直接加载到标准 Agent。

算法与神经元干预是两个维度：例如QMIX是算法，ReBorn/ReDo是附加干预。以下为代码存在性与入口整理，不表示已逐项复现或验证论文效果。

| 算法 | baseline | ReBorn | ReDo回收 | 周期重置 |
| --- | --- | --- | --- | --- |
| QMIX | qmix | qmix_b | qmix_r | qmix_s |
| QPLEX | qplex | qplex_b | qplex_r | qplex_s |
| VDN | vdn | 无上游配置 | vdn_r | vdn_s |

现有 QMIX、QPLEX 保留原作者的 baseline 与 `_b` 配置；IQN/DMIX、RMIX 及未使用的集中式 Agent/Controller 已从当前训练入口移除，旧来源记录仍保留。`_r`/`_s`配置由对应baseline仅改变name补齐；不擅自给VDN增加ReBorn配置。learner里有分支不等于每个组合都已实测可用。

- 原训练循环`src/run.py`按name中的`_b`/`_r`/`_s`分别调用`reborn()`/`recycle()`/`reset()`。
- 调用时机是测试间隔计数达到T，原缺省T=2；不能直接说每两次梯度更新干预。检测通常使用最新replay batch。
- QMIX/VDN共用q_learner；QPLEX用dmaq_qatten_learner。
- `reset`只按作者代码作周期重置称呼，不直接等同其他论文的Reset或Shrink-and-Perturb。
- ReDo是ReBorn仓库自己的回收实现，不宣称与ReDo原作者代码逐项相同。KNIFE尚未实现。

## 单层前馈 VDN

通过 `scripts/run.py --suite smac --method baseline` 使用，`--algorithm` 指定 `vdn`。当前 TS5 单层 FT 基线使用 `--suite smacv2 --method baseline --protocol configs/continual/action_preference/ts5/vdn_ft.json`。旧任务迁移驱动的状态加权神经元记录属于历史实验，仅以当时源码快照复现。

## 组间动作偏好回放（IGAPR）与论文方法 PEAR

项目总研究方法为 **IGAPR（Inter-Group Action Preference Replay，组间动作偏好回放）**，最终方案未定；当前论文暂用方案与新实验默认主方法为 **PEAR（Preserving Preferences with Evolving Action References）**，采用 Top-1 锚点与动态参考 Q 更新，三套持续学习驱动共用 `drivers/continual/common/pear.py`、`src/learners/pear.py` 与 `drivers/continual/memory/cpr_simple.py`。

1. **零额外交互记忆构建（`td_top_return`，2026-12-23 起默认）。** 阶段末清空 TD 池前，直接从当前阶段在线 TD 回放池尾部最近 `td_return_window=1000` 个完整回合中按 `(回合累计回报降序, 回合由新到旧)` 选至多 100 条完整轨迹（无论胜负），再由阶段末在线网络前向展开计算初始参考 Q。该机制天然统一二元胜负与标量回报环境，并避免 0 胜空池退化（复现历史纯胜局 rollout 可显式指定 `action_set.episode_selection="win_only"`）。
2. **选择性动作偏好约束。** 在每个历史智能体决策上，PEAR 以参考 Q 最高的合法动作 $a^+$ 为锚点（IGAPR 泛化为有序分组间的跨组动作对），按参考 Q 总体标准差（下限 `q_scale_floor=0.1`）归一化参考差，仅筛选严格正差且满足 `min_gap`（默认 `0.5`）的动作对，施加平移截断 Softplus 损失（目标间隔 `margin=0.5`、温度 `1.0`、权重 `1.0`）。每次偏好更新从每个非空历史任务采样 8 条完整轨迹，任务内有效决策与任务间均等权。
3. **独立验证门控的参考 Q 更新（128 局独立验证 + `ge`，2026-12-25 统一默认）。** 初始基准与每阶段末刷新判定均使用与过程评测、阶段末报告及终评隔离的 4 个验证种子（每种子 32 局，共 128 局）。当旧任务当前验证表现**达到或超过**历史最佳（$v_{j,k}\ge B_j$，`comparison="ge"`）时，用当前在线网络在原有轨迹上从初始隐状态展开重算并整池替换参考 Q，随后按新参考重选锚点与动作对（复现历史严格大于门控或阶段末门控时显式指定 `comparison="gt"` 或沿用原提交）。

现役代码入口为 `--method tkpr_cpr_simple_truncated_softplus`（持续学习偏好入口省略 `--method` 时默认解析为此主方法）。组合配置（含 `Top-1`、`Set-Top2`、`Set-Hyst`、`good-1`、`PI` 与 `Value Cloning`）见[持续学习组合配置](../configs/continual/components/README.md)；历史 TS5-1M 截断 Softplus 实现与对照见[实现说明](VDN_ACTION_SET_PREFERENCE.md#igapr-的参考-q-更新与截断-softplus)。

### 现役变体、分组形式与历史名称

| 名称 | 规则与定位 | 仓库标识与说明 |
| --- | --- | --- |
| **PEAR / IGAPR（Top-1 两组）** | 参考 Q 最高的一个合法动作单独为锚点，其余合法动作为备选；`td_top_return` + 截断 Softplus + 128 局独立验证 `ge` 刷新。 | 现役主方法与默认入口 `tkpr_cpr_simple_truncated_softplus`（`k=1, min_gap=0.5, margin=0.5`）。早期固定参考原生版为 `topk_preference`（`k=1`、普通 Softplus）。 |
| **Set / Set-Top2 / Set-Hyst** | 从与历史最优归一化差距 `< positive_gap` 的近优动作中按当前 Q（或滞后选择器 `positive_selector=hysteresis`）动态选代表，保护其领先高代价负集。 | 通过 `tkpr_cpr_simple_truncated_softplus` 的可选参数 `positive_gap` / `positive_top_k` / `positive_selector` 启用，见 `configs/continual/components/method/set_top2.json`。 |
| **Value Cloning（机制对照）** | 与 PEAR 共用同一 `td_top_return` 记忆构建与 8 条/任务采样，但对全部可行动作施加静态参考 Q-MSE 损失，不做验证刷新。 | `--method value_cloning`，详见 [VALUE_CLONING.md](VALUE_CLONING.md)。 |
| **IGAPR（Q 差阈值两组）** | 按动作与最优动作的参考 Q 差划分 Good／Bad，Good 可以含多个动作。 | `good-1`（`good_gap=1.0`）及历史 ASPR / ASPR-2G / ASPR-Pairwise 系列（`aspr_preference`）。 |
| **IGAPR-3G／IGAPR-4G** | 确定性一维 K-means 得到至多三组／四组，相同参考 Q 不拆组。使用通过筛选的跨组对。 | 历史 ASPR-3G／ASPR-4G 对应固定参考版本 `aspr_3g_preference`／`aspr_4g_preference`。 |
| **IGAPR-3G-Adjacent** | 沿用三组划分，仅约束相邻组之间的入选动作对。 | 历史 ASPR-3G-Adjacent，`aspr_3g_adjacent_preference`。 |

同一套 VDN 驱动也支持[完整动作排序与 Top-1 偏好保持](VDN_ACTION_SET_PREFERENCE.md#完整动作排序与-top-1-偏好保持)。全排序可选 `--method full_rank_preference`（Softplus）、`--method full_rank_preference_unfiltered`（无间隔筛选的 Softplus）或 `--method full_rank_preference_relu`（无 margin 的 ReLU）。首选动作偏好可选 `--method top1_preference`（成对 Softplus）、`--method top1_max_preference`（最强竞争动作的平方 hinge）或 `--method top1_unfiltered_preference`（取消置信度硬筛选的加权 Softplus）。[TKPR](VDN_ACTION_SET_PREFERENCE.md#top-k-偏好回放tkpr) 使用 `--method topk_preference` 选择，由 K 限定参与 FRPR Softplus 的动作对；`--method tkpr_refresh` 复用 TKPR-K1 损失，按历史任务分别采样并在阶段末刷新成功轨迹池。[FRPR-Raw 与 FRPR-RawLoss](VDN_ACTION_SET_PREFERENCE.md#frpr-raw-与-frpr-rawloss) 分别移除全部 Q 值标准化和仅移除损失中的当前 Q 缩放。

[TKPR-CPR](VDN_ACTION_SET_PREFERENCE.md#当前策略重评估偏好回放tkpr-cpr) 使用 `--method tkpr_cpr`，保持 K1 总8条历史采样，通过阶段末任务性能门控和状态置信度选择更新保存轨迹的参考 Q；保留原始 Q 与逐状态来源。

[CPR-Simple 的普通 Softplus 与 Margin Hinge](protocols/TS5_CPR_SIMPLE_HINGE.md) 分别使用 `tkpr_cpr_simple` 和 `tkpr_cpr_simple_hinge`，沿用上述动态参考机制和逐旧任务采样，提供损失对照。通用运行默认值见[实验用法](EXPERIMENTS.md#新实验默认设置)。

### Shapley 与随机筛选 FRPR

shapley_selected_frpr 和 random_selected_frpr 在原 FRPR 有效动作对上应用离线筛选掩码。真实单点动作分支提供精确 Shapley 枚举所用的联盟价值。协议、覆盖要求和调度入口见 [SZC Shapley-FRPR](results/behavioral-analysis/szc-vdn64-shapley-frpr/README.md)。

## 用户方法

`drivers/continual/protection.py`、`release_schedule.py`、`detection_common.py`为状态加权Mixer W/V软保护；`neuron_records.py`为名单和频次记录。导入自已停止的latest_ramp工程，不导入其旧队列或结果。

参考配置：`configs/continual/task_transfer/knife_fig6.json`。公式omega=c/mean(c)，A=sum(omega*abs(z))/N；阈值严格大于3，最近32训练回合，实际参数更新系数0.1，最新集合替换，退出后100000环境步线性恢复；未定义检测按原实现记录与处理。仅是已导入实现和参考设置，不固化为所有未来实验要求。

## 环境覆盖

- `--suite smac` 支持静态地图与[原版 Marines / SZ 序列](SMAC_SEQUENCES.md)，序列支持 VDN、QMIX 及 Padding / PIA。
- `--suite smacv2` 按协议选择通用漂移与切换、TS5、偏好训练、历史训练及离线分析。
- `--suite lbf` 支持五阶段协作采集序列。
- ReBorn/ReDo/reset尚未接入连续任务驱动，未来做这些比较时必须补接阶段调度并说明口径，不能仅把静态地图入口的可用性当作连续任务支持。

## Configurable soft-protection locations (2026-10-30)

The continual QMIX driver now accepts any configured subset of A/W/V:
- A: `agent.net[1]`, the first shared-agent ReLU output (64 units). Associated parameters: `agent.net[0]` input rows/bias and `agent.rnn.weight_ih` input columns.
- W: `mixer.hyper_w_final[2]`; V: `mixer.V[2]` (64 units each), with the same incoming rows/bias and outgoing columns as the previous W/V implementation.

For A, each state's activity is the mean absolute activation over agent histories. The state weight is the same counterfactual team-Q sensitivity c/mean(c) used for W/V. Thus A_j = sum_state omega(state) * mean_agent abs(z_agent,j) / N. Thresholding remains strictly >3 within each eligible layer. Shared Agent parameters are scaled once, not five times. Only configured layers are screened/protected/recorded. All-one frozen gates and shared output biases stay outside protection; target copies follow the original schedule. Protection scales the post-RMSprop increment, preserving optimizer state. Latest selection replacement and 100k-step linear recovery are unchanged.

`results/location_ablation_seed1111/implementation_validation.json` records offline checks on an existing 32-episode batch: explicit state-agent A statistic, exact old/new W/V equality, no model/RNG/hidden change, and real RMSprop increments at 0.1/0.55/1 for all four configurations. No new SC2 smoke training was run. Assertions in the offline checker are not in the training execution path.

## Optional phase control (2026-10-31)

Continual soft protection accepts zero-based `method.active_phases` and `method.detection_phases`. Outside active_phases, enter() clears both protected and recovering sets immediately (all increments scale 1), while retaining detection identities for provenance. detection_phases limits boundary screening. Omitting these keys preserves existing behavior. The ABA experiment explicitly selects W/V, screens phase 0 and protects phase 1 only; see docs/EXPERIMENTS.md.

## TRHR

静态 SMAC 的 TRHR 作用于标准 Agent 唯一的隐藏 ReLU（`net[1]`）。[原版 TRHR A2](TRHR.md) 记录旧模型的实验设计。

## VDN 历史探测集重评估（CHI）

项目默认采用原版 CHI。用当前网络重评估历史探测集，按层内归一化分数严格大于 3 选出本轮名单，再用它替换保护名单。标准 VDN 保护唯一前馈层 A。

历史实现（已退役，仅适用于原始提交）：原先通过 `scripts/run.py --method softprotect_chi` 启用。`--ts3-role full` 或 `branch` 省略分组时，VDN 默认使用 `A_chi`。单层参考协议为 `configs/continual/neuron_protection/chi/ts5_vdn_1ff_chi.json`。使用 `--ts3-role prefix` 保存无保护 A 前缀和固定探测集，再以 `--ts3-role branch --parent <prefix目录>` 续训。

每个阶段保留最近至多 32 局完整训练轨迹。阶段末用在线 Agent 计算 VDN 单智能体替换动作的最大 Q 差，在有效存活智能体间取均值作为状态协作敏感度 `c`，再按该探测集的有效状态均值计算 `omega = c / mean(c)`。将轨迹及对齐的权重保存为 `chi_probes/phase*.th`，与训练 replay 分离。重评估时逐局从零隐状态开始，按时序重放观测、动作历史和 agent ID，复用固定权重。排除死亡智能体、无效动作、padding 和仅用于 bootstrap 的末状态。

每个任务先计算 `mean_state(omega * mean_live_agent(abs(activation)))`，再除以本任务的层内均值。对本轮各任务的归一化分数逐神经元取最大值。选择沿用配置的全层 top-k 或严格阈值，分数并列时优先较小索引。本轮入选单元的输入权重行、偏置和 GRU 输入列的实际 RMSprop 增量系数为 0.1。退出名单的单元在 100000 环境步内线性恢复。本轮无有效分数时使用空名单。显式选择 `A_chi_union` 可运行保留历史入选名单的变体。探测或重评估异常另记 `chi_errors.jsonl`。每轮逐任务分数、最大值和名单写入 `chi_assessments.jsonl`。

设计借鉴 SPG §3.2 中随网络变化重新评估历史任务重要性的思路。VDN 使用共享 Q 输出和各历史任务自己的固定探测集，以无梯度的响应统计评估。参见 [Parameter-Level Soft-Masking for Continual Learning](https://proceedings.mlr.press/v202/konishi23a.html)。

## 持续学习基线

2026-12-09 新增 Online EWC、MAS 与标准全网络 A-GEM 三个持续学习基线，作为独立 `continual_method` 协议字段接入现有 VDN64 训练框架；默认配置为 TS5-1M 的 `vdn_ewc_1m.json`／`vdn_mas_1m.json`／`vdn_agem_1m.json` 同名路径（见[持续学习基线](CONTINUAL_BASELINES.md)）。它们与既有 IGAPR、GAC-VDN、VDN-FT、VDN-ER 的实现和结果各自独立，不改变已有方法语义。重要性按 MEAL VDN 的 Q 输出敏感度平方估计，不是策略 Fisher；A-GEM 为全部共享参数的约束，不是现有的 A2 Local GEM。

[MEAL 机制参考](MEAL_DESIGN_REFERENCE.md)及[固定版本源码](../references/meal/README.md)用于自己的神经元机制和持续学习设计；三个新增基线只参考这些静态材料，不复制上游代码，也不声称完成 MEAL 复现。其余 EWC/MAS/A-GEM/CBP 材料仍作为设计参考，不自动组织对照实验。

`configs/continual/neuron_protection/chi/ts5_vdn_1ff_chi.json` 为种子 3535 的 64 宽度配对实验。每套序列共享无干预 A 前缀，前缀保存固定探测集与原版阈值选择，B–E 分别运行 CHI 与原版历史并集软保护。两组严格使用层内分数 >3，各任务 2M 环境步，评价含初始未见任务、阶段末全部已见任务和下一未见任务。Windows 使用其已安装的 SC2 版本，两组在同一主机运行。

Windows 启动器为每次运行设置独立的 `runs/<run-id>/tmp`，并将 TEMP/TMP 传给训练与评估子进程，隔离 SC2 的 `StarCraft II/TempLaunchMap.SC2Map`。共享驱动的评估重试覆盖协议断连、启动连接失败与创建地图的 InvalidMapData。重试仍使用同一环境种子，并恢复该种子块起始 RNG。周期评估重试耗尽时记录错误并跳过该次评估，正式阶段评估仍按原规则报告失败。

2026-11-11 Windows 配对实验的 attempt001 前缀在 TS5 的 800013 步因上述评估异常失败，对应方法分支尚未开始。阶段内未保存训练检查点，修复后以新 attempt002 从 A 重新训练，失败产物保留。

# 持续学习协议

新实验省略项采用[默认设置](../../docs/EXPERIMENTS.md#新实验默认设置2026-11-29)。单前馈层 VDN64、原生 TKPR-K1、FT、min-gap 0.5，批次默认种子 2222/3535；同种子共享初始任务训练状态和偏好记忆，之后由各分支自身策略生成历史。派生协议应显式记录这些生效值。

| 目录 | 用途 |
| --- | --- |
| [action_preference/szc](action_preference/szc) | SZC 的 FRPR、T1PR、TKPR、`tkpr_refresh`、ASPR、ASPR-Max 及对照。共享前缀使用 `szc_vdn64_tkpr_k1_shared.json`。 |
| [action_preference/ts5](action_preference/ts5) | TS5 seed 3535 的 TKPR-K1、TKPR-Refresh、VDN-FT、VDN-ER 及 `tkpr_cpr.json` 独立协议；五阶段各 2M，使用同一单前馈层 VDN。CPR 保持 K1 的跨任务总8条采样。 |
| [action_preference/pair_structure](action_preference/pair_structure) | SZC-1M 动作对结构消融。 |
| [action_preference/pair_ratio](action_preference/pair_ratio) | SZC-1M Top-1 约束比例消融。 |
| [action_preference/pair_distance](action_preference/pair_distance) | SZC-1M Top-1 加 Near、Mid、Far、随机和 MaxGap 额外对结构比较。 |
| [action_preference/pair_gap_far_mid](action_preference/pair_gap_far_mid) | SZC-1M Far/Mid 额外动作对的 Q-gap 0／0.5 筛选比较。 |
| [action_preference/pair_gap_matched](action_preference/pair_gap_matched) | SZC-1M K1 与归一化 Q-gap 最优匹配的非 Top-1 对比较。 |
| [action_preference/examples](action_preference/examples) | 动作集合协议示例。 |
| [action_preference/historical](action_preference/historical) | 历史首跑和回访协议，包括累计 ε 的早期 SZC T1PR 与 ASPR-Max。 |
| [neuron_protection/softprotect](neuron_protection/softprotect) | A/W/V、异质 Agent、TS3/TS4 软保护与历史对照。Windows 128 单元软保护协议仍可定位。 |
| [neuron_protection/chi](neuron_protection/chi) | 保留任务的 CHI 与 CHI + TRHR。 |
| [neuron_protection/trhr](neuron_protection/trhr) | TS3/TS4 的 TRHR 析因协议。 |
| [gradient_constraint/gem](gradient_constraint/gem) | TS3 的 A2 局部 GEM 两种协议。 |
| [task_transfer](task_transfer) | 通用 continual 协议、TS5、TS3-0.5M 和任务历史训练。 |
| [macpro](macpro) | MACPro Marines / SZ 传统 SMAC 序列（`marines.json`、`sz.json`），VDN-FT 与 IGAPR 共用。 |
| [analysis](analysis) | 使用冻结检查点的网络相似性分析。 |

新实验按研究方向选择协议，向 `scripts/run.py --protocol` 传入仓库相对的新路径。用 `--dry-run` 核对生效值与实际驱动。默认连续学习协议为 `task_transfer/knife_fig6.json`。项目标准探索调度为 `epsilon_on_switch: per_task`，历史协议可显式使用 `cumulative_no_restart`。共享前缀与分支使用同一协议版本。

[path_aliases.json](path_aliases.json) 将老的平铺路径映射到新位置。统一启动入口会解析旧路径，历史调度命令可沿用原值。这次迁移保留已有 JSON 的内容与协议 ID。复现请以对应运行的 `protocol.json`、`config.json`、`launch.json` 和源码版本为依据。历史快照中的旧路径原样保留。已退役参考继续保存在[原归档目录](../archive/continual/README.md)。本次归入上述研究目录，未另建 `legacy/` 迁移已知历史实验协议。

[方法说明](../../docs/METHODS.md) · [实验用法](../../docs/EXPERIMENTS.md)

## MACPro

`macpro/marines.json` 与 `macpro/sz.json` 是 MACPro 原版任务序列的迁移协议：任务顺序、地图与阵容取自 MACPro 官方代码，episode limit 优先使用仓库既有 SMACv2 地图配置（四个仓库无配置的地图取 MACPro 值并注明依据），每任务 500000 环境步（4 × 500000 = 2M）。任务切换时我方/敌方数量、观测结构与动作数量变化，由 `drivers/continual/macpro_*` 在组内固定宽度处理。VDN-FT 用 `--method baseline`，VDN-IGAPR 用 `--method topk_preference`，两者读同一协议文件。启动命令、填充口径与验证状态见 [MACPro 协议](../../docs/MACPRO_SMAC.md)。

## SZC-1M

2026-11-19 新增每任务 1M 的 S→Z→C 版本，累计阈值为 1M/2M/3M，完整路径名义 3M 训练环境步，在阈值后的完整回合结束切换。

- 偏好回放与基线入口使用 `action_preference/szc/szc_vdn64_ft_preferences_1m.json`，从同目录 `szc_vdn64_ft_preferences.json` 派生。
- 双层 VDN A2 CHI 入口使用 `neuron_protection/chi/szc_vdn64_ft_a2_chi_1m.json`，从同目录 `szc_vdn64_ft_a2_chi.json` 派生。

两份协议沿用各自母版的模型、方法参数、逐任务探索与评价设置。方法专用协议如 TKPR 的 K 设置应以所选方法协议为依据，再派生相同阶段预算。此次配置创建仅设置预算版本，具体训练方法与种子由运行指令选择。

两组 seed 3535 动作对消融的设置、诊断及启动命令见 [SZC-1M 动作对消融](../../docs/SZC_PAIR_ABLATIONS.md)。

双种子 Top-1 加额外对结构与 Far/Mid Q-gap 消融见 [SZC-1M 动作对距离实验](../../docs/SZC_PAIR_DISTANCE.md)。

复用 seed 3535 旧参考线的 Gap-Matched-NonTop1 单分支见 [SZC-1M 非 Top-1 Q-gap 匹配实验](../../docs/SZC_PAIR_GAP_MATCHED.md)。

双层 VDN64 的 TKPR-K1／R2／R3 单排名消融使用 `action_preference/szc/szc_vdn64_tkpr_rank_position.json`，沿用 2M × 3 的共同前缀协议。

## TS5-1M

2026-11-23 新增 TS5 每阶段 1M 变体。双方依次使用 5S、5Z、5C、2S3Z、2Z3C，累计阈值 1/2/3/4/5M，完整路径名义 5M。阶段边界沿用达到阈值后的完整回合结束处理。

基础配置为 `task_transfer/ts5_1m.json`，其 `id` 按统一入口的 suite 匹配要求使用 `ts5`，阶段阈值和协议路径标识此预算变体。该入口支持单前馈层 VDN 基线。

`action_preference/ts5/` 下的 `vdn_ft_1m.json`、`vdn_er_1m.json`、`tkpr_k1_1m.json`、`tkpr_refresh_1m.json` 分别从同名 2M 母版派生，沿用各自的方法、回放、模型、探索和评价设置。使用 `scripts/run.py --protocol` 显式选择所需预算和方法版本。此次配置实现的训练方法、种子及运行编号由后续实验指令指定。

TS5-1M CPR四组共同前缀协议见[执行与数据审计说明](../../docs/TS5_CPR_1M_PROTOCOL.md)，入口配置为 `action_preference/ts5/cpr_shared_1m/`。CPR独立1M配置为 `action_preference/ts5/tkpr_cpr_1m.json`。

2026-12-09 新增三份持续学习基线配置，均由 `vdn_ft_1m.json` 派生且除 `id` 与 `continual_method` 外逐字段一致：`vdn_ewc_1m.json`（Online EWC）、`vdn_mas_1m.json`（MAS）、`vdn_agem_1m.json`（标准全网络 A-GEM）。三者均为 `--method baseline` + `replay_on_switch: ft`，历史约束来自各自方法状态而非 ER 回放；说明与启动命令见[持续学习基线](../../docs/CONTINUAL_BASELINES.md)。

## 两任务交替 SZ-ALT-1M

2026-12-05 新增 `action_preference/alternating/sz_alt_1m.json`，序列 S→Z→S→Z→S→Z，双方镜像 5v5，每阶段 1M、全程名义 6M。S 是追猎者，Z 是狂热者。它是 TS1-ALT 的 1M 六阶段变体。

协议采用单前馈 VDN64，逐任务 ε、FT 及完整共享前缀；原生 TKPR-K1 的 K=1、min-gap=0.5。同协议可通过 `--method baseline` 运行基线。阶段末逐任务去重评价并输出 ACC/BWT/FWT。FWT 只统计 Z 的首次进入。周期评价的 phase_start 记录用于比较回访时更新前的表现，阶段内曲线用于分析恢复。偏好方法按原生实现保存各已完成阶段的记忆，包含回访阶段。

统一入口的配置预览如下。seed 是入口核对示例。

```sh
.venv/bin/python scripts/run.py --suite vdn_action_set --algorithm vdn_1ff \
  --method topk_preference --seed 2222 --run-id preview_sz_alt_1m \
  --protocol configs/continual/action_preference/alternating/sz_alt_1m.json --dry-run
```

生成其他两个任务、轮数或阶段预算时使用独立输出路径。`--cycles` 表示 A-B 对数，例如三轮为六阶段。

```sh
python3 scripts/make_alternating_protocol.py --tasks stalker colossus \
  --cycles 4 --stage-steps 2000000 \
  --output configs/continual/action_preference/alternating/sc_alt_2m_4cycles.json
```

可选任务为 stalker、zealot、colossus，需选择两个不同任务。生成工具沿用现有 RMSprop SZC 协议的环境及评价设置。阶段末评价中的任务按身份去重，回访 BWT 对照最近一次学完该任务的表现。

## TS5-0.5M

2026-12-07 新增 TS5 每阶段 500,000 训练环境步版本。双方镜像阵容按 5S→5Z→5C→2S3Z→2Z3C 切换，累计阈值为 0.5/1/1.5/2/2.5M，完整路径名义 2.5M。到达累计阈值后结束当前完整回合。

基础协议使用 `task_transfer/ts5_0p5m.json`，suite 校验 ID 为 `ts5`。现有四方法预算变体位于 `action_preference/ts5/`，分别为 `vdn_ft_0p5m.json`、`vdn_er_0p5m.json`、`tkpr_k1_0p5m.json` 和 `tkpr_refresh_0p5m.json`。这些配置从各自 1M 协议派生，修改阶段预算及偏好协议 ID，沿用各母版的其余参数。

2026-12-09 另新增三份持续学习基线 0.5M 配置，由 `vdn_ft_0p5m.json` 派生且仅 `id` 与 `continual_method` 不同：`vdn_ewc_0p5m.json`、`vdn_mas_0p5m.json`、`vdn_agem_0p5m.json`。它们沿用五阶段各 500k、共 2.5M 的 TS5-0.5M 预算和 FT 回放，说明见[持续学习基线](../../docs/CONTINUAL_BASELINES.md)。

基础配置通过 `scripts/run.py --suite ts5 --algorithm vdn_1ff --method baseline --ts3-role full --protocol configs/continual/task_transfer/ts5_0p5m.json` 使用。偏好及回放配置通过 `--suite vdn_action_set` 选择相应方法。启动预览使用 `--seed`、唯一 `--run-id` 和 `--dry-run`，训练按明确运行指令提交。

## 固定我方任务精简（2026-12-09）

当前固定我方任务仅保留TS3的0.5M版本，协议为 `task_transfer/ts3_0p5m.json`，五阶段共2.5M。通过 `--suite vdn_action_set` 和共享前缀角色使用。已撤销任务的旧协议和旧实验产物已清理，详见 [维护记录](../../docs/maintenance/task-retirement-20261209/README.md)。

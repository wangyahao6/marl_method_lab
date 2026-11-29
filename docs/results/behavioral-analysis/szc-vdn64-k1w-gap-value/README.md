# SZC · TKPR-K1-W 置信度的反事实价值

## 结果

**Action Gap 在这批历史状态上未显示出可稳定排序的平均团队回报优势。** 三任务、两训练种子等权汇总后，[0.25, 0.5) 档的平均 ΔG 最大，为 **+0.262**（95% CI [0.058, 0.469]）。最高档比最低档的平均 ΔG 只高 **+0.018**（95% CI [−0.298, 0.324]）。

| Action Gap | 配对数 | 原始 episode 数 | 平均 ΔG [95% CI] | P(ΔG > 0) | Top-1 / Top-2 胜率 | 胜率差（百分点） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [0, 0.25) | 180 | 102 | +0.124 [−0.114, 0.339] | 47.22% | 77.22% / 72.22% | +5.00 |
| [0.25, 0.5) | 180 | 107 | +0.262 [0.058, 0.469] | 50.00% | 80.56% / 73.89% | +6.67 |
| [0.5, 1) | 180 | 99 | +0.099 [−0.095, 0.289] | 51.67% | 75.56% / 71.67% | +3.89 |
| [1, 1.5) | 180 | 94 | +0.048 [−0.129, 0.222] | 53.89% | 75.56% / 73.89% | +1.67 |
| [1.5, +∞) | 179 | 94 | +0.141 [−0.126, 0.378] | 54.66% | 78.18% / 73.12% | +5.06 |

**回报差的点估计不单调，正回报差的比例点估计随档位升高。** 最高档与最低档的正回报差比例相差 +7.43 个百分点，95% CI 为 [−2.52, 16.99]。在 S 和 Z，[0.25, 0.5) 档的平均 ΔG 点估计最大，分别为 +0.666 和 +0.105。在 C，最大值出现在 [0, 0.25)，为 +0.134。S 从 [0.25, 0.5) 升至 [0.5, 1) 时平均 ΔG 下降 0.428（95% CI [−0.848, −0.032]）。Pilot 和扩样单独统计时，最高档均值分别为 −0.176 和 +0.304，说明该档估值对所抽决策敏感。两批可以取自同一原始 episode，合并时按原始 episode 聚类。[分组数据](group_statistics.csv) · [相邻与首尾档配对差](gap_contrasts.csv)

![旧策略归一化 Action Gap 与配对折扣团队回报差](gap_return.png)

**对 TKPR-K1-W 状态权重的启示。** 在更贴近训练记忆的 696 个原始胜局配对中，最高档的平均 ΔG 点估计最大（+0.465，95% CI [0.241, 0.715]），但五档均值依次为 +0.343、+0.396、+0.364、+0.257、+0.465。最高档相对最低档的差为 +0.121，95% CI [−0.171, 0.425]。胜局子集按 A 获胜定义，因此 A 胜率固定为 100%。这些结果支持在胜局记忆中保留旧 Top-1 的局部价值，仍不足以支持按 `g / mean(g)` 线性提高权重。下一步先用留出的原始 episode 和训练种子校准 `g` 对 ΔG 和翻胜负风险的预测，比较等权与向等权收缩的有界权重；校准稳定后再做同前缀的持续学习对照。当前估计针对单状态、单智能体、Top-1→Top-2 和冻结的旧策略延续。TKPR-K1-W 训练时还会使用其他满足 `min_gap=0.5` 的 Top-1 排序对，其效果需单独评价。[胜局子集分组](successful_history_statistics.csv) · [胜局子集档间差](successful_history_contrasts.csv)

## 数据与状态重放证据

合计 **899 个通过核验的配对，来自 144 个原始 episode**。Pilot 300 对，扩样 599 对。C/2222 的环境种子 303223 在最高档只有 4 个剩余候选，少于计划的 5 个。全部已选状态均完成。两臂最大观测、全局状态、合法动作和前缀奖励误差均为 0，目标状态哈希及 Q、隐藏状态全部匹配。两臂均无超时。训练种子、环境种子、实际配置、检查点及其 SHA-256 可从清单和逐状态 CSV 关联。

- [逐状态配对 CSV](pairs.csv) 包含 `sample_stage`、原始 episode、智能体与干预步、两臂联合动作、折扣回报、胜负、目标哈希和逐帧核验摘要。
- [扩样清单](manifest.json) · [完整性核验](completion.json) · [独立导出核验](export_verification.json) · [Rollout 脚本](rollout.py) · [统计脚本](summarize.py)。
- 原始逐步奖励与调度记录保存在实验主机的仓库目录 `results/szc_gap_value_20261129_pilot_attempt003/` 及 `results/szc_gap_value_20261129_expansion_attempt001/` 保存。扩样的 `final_lf/` 中是根据已选样本和候选短缺复核后的汇总。新增训练步数为 0。


## 数据与协议

- 使用[共享前缀实验](../../comparisons/szc-vdn64-tkpr-k1-shared/README.md)的双层 VDN64 和镜像 5v5 SZC，训练种子为 2222、3535。S 来自各自的共享 S 末模型和历史记忆，Z、C 来自 TKPR-K1-W 自身对应的阶段末模型和历史记忆。合并原采集 `success.th` 与 `failure.th`，按环境种子和局序恢复。不增加训练或搜索。C 来自最终阶段，作为同一口径的机制补充。
- 存活、至少两项合法动作的智能体决策进入候选池。置信度为合法动作 Top-1 与 Top-2 的 Q 差除以总体标准差（下限 0.1）。同分动作按动作索引升序。置信度沿用既有 [AGR](../szc-vdn64-greedy-action-agreement/README.md) 与[旧 Q regret](../szc-vdn64-action-regret/README.md) 的五档口径。
- Pilot 对每个任务和训练种子的五档各取 10 个决策，在四个原环境种子块间分配名额，从每块前四局随机无放回抽取。扩样以每块前六局为候选池，排除 Pilot 决策，每个任务、训练种子和置信度档计划再抽 20 个。抽样不依赖反事实结果。单位是单个智能体的一次决策，同一历史局可以贡献多个决策。
- A 从归档初始条件运行冻结旧策略的完整贪婪轨迹，同局不同决策共享这一在线基准。B 用相同的 SC2 建局种子以及 Python、NumPy 随机种子，先按原顺序重放同块前面的完整 episode，再重放目标 episode 的联合动作前缀。在决策点保留其余智能体的贪婪动作，仅将目标槽位的旧 Top-1 改为 Top-2。每个 episode 的 BasicMAC 从零隐藏状态开始。首步历史动作输入为零，之后使用各自分支实际执行的动作 one-hot。两个条件继续使用各自在线观测、实际动作历史和合法动作掩码，贪婪运行同一冻结旧模型至环境结束。
- A 全局重现归档的帧、动作、奖励和终局。B 在干预前逐步核对 `obs`、`state`、`avail_actions`、已执行动作、奖励和终局，离散比较完全一致，连续量绝对误差上限为 `1e-6`。目标帧的 SC2 完整 raw observation、适配器可见性缓存、出生配置及 Python/NumPy RNG 与 A 做哈希逐字节比较，在线 Q 和隐藏状态要求逐元素相同。回报取原配置中的环境塑形团队奖励，以干预步为折扣零点，`gamma=0.99`。达到局长上限按原环境终止，按环境 `battle_won` 判胜。
- CI 为 10,000 次配对 episode 簇 Bootstrap 的百分位区间。先在任务×训练种子层内，抽取原始 episode 及其全部已采样决策，保留 A/B 成对关系与分箱间协方差。层内按决策计权，跨训练种子与任务等权。胜率差以百分点表示。区间反映已使用训练种子内的采样误差。分组与档间区间为逐项 95% 区间。

## 重放核验与 Pilot

固定 SC2 seed 的初次诊断在 `obs` 上测到差异，最大值 1.0。检查发现原环境的 `get_obs` 会随机打乱智能体遍历顺序，并维护跨步可见性缓存。还原原采集的 Python、NumPy RNG 和读帧顺序后，S、Z、C 各四局的探针全部逐帧复现。快速存读档的 raw observation 校验失败，正式执行采用联合动作前缀重放。[探针记录](replay_probe.json)

重用进程时，每个分支仍重新调用 SC2 `CreateGame` 并核实种子，然后从归档序列起点重放。Z/2222 的一个环境种子块以两种方式执行全部 13 对，干预联合动作、目标哈希、逐步奖励、胜负和终止类型完全一致。[冷启动与进程重用对照](process_reuse_audit.json)

Pilot 汇集了三次调度批次中已完成的原定种子块，后两次分别使用同进程重新建局和种子块内部 CPU 并行。三个批次使用相同的样本选择规则。300 对来自 95 个不同的原始 episode，观测、全局状态、合法动作和已比较奖励的最大误差都是 0。逐对 ID、返回、结局和分组指标已从原始 JSONL 独立核验。[Pilot 清单](pilot_manifest.json) · [Pilot 核验记录](pilot_audit.json) · [Pilot 分组结果](pilot_group_statistics.csv)

## 复跑

在含原 `runs/` 和 `runtime/SMACv2StarCraftII` 的 Ubuntu Method Lab 中执行。使用新的输出目录，并在核验小规模结果后提交扩样。

```sh
analysis=docs/results/behavioral-analysis/szc-vdn64-k1w-gap-value
.venv/bin/python "$analysis/rollout.py" plan results/szc_gap_value_pilot_new \
  --runs runs --warm-games --workers 3
.venv/bin/python scheduler/service.py submit results/szc_gap_value_pilot_new/plan.json

.venv/bin/python "$analysis/rollout.py" plan results/szc_gap_value_expansion_new \
  --runs runs --previous results/szc_gap_value_pilot_new --warm-games --workers 5
.venv/bin/python scheduler/service.py submit results/szc_gap_value_expansion_new/plan.json
```

# TS5-1M IGAPR 截断点消融

## 参考 Q 更新与损失截断

使用[四组配对报告](parameter-ablations/ts5-igapr-reference-q-truncation/README.md)和[逐种子因子差值](parameter-ablations/ts5-igapr-reference-q-truncation/factorial_contrasts.csv)，比较固定与更新参考 Q 条件下的截断收益。该批次同种子共享 A 前缀，后续由各分支自行采集成功轨迹。

## 固定截断点消融，共享逐阶段历史

[固定截断点实验报告](parameter-ablations/ts5-igapr-fixed-margin-sweep/README.md)包含固定 0、0.25、0.375、0.5 各两个种子，共八条续训。同种子四档共用 A 前缀，并读取相同的逐阶段历史轨迹和参考 Q。分析固定截断点时，使用本批重跑的 0.5 作为配对对照。该组与下文的自生历史 0.5 分属不同运行。

- 将[运行清单](parameter-ablations/ts5-igapr-fixed-margin-sweep/runs.csv)、[阶段指标](parameter-ablations/ts5-igapr-fixed-margin-sweep/stage_metrics.csv)和[在线动作诊断](parameter-ablations/ts5-igapr-fixed-margin-sweep/margin_activity.csv)按 `run_id` 连接。在线诊断的 `historical_task=all` 行为阶段总计，可比较激活比例、排序违反率和 Top-1 Flip Rate。
- [配对差值](parameter-ablations/ts5-igapr-fixed-margin-sweep/paired_by_phase.csv)按种子、A 前缀和阶段匹配，差值为所列截断点减 0.5。[历史输入清单](parameter-ablations/ts5-igapr-fixed-margin-sweep/shared_reference_memory.csv)记录阶段实际读取的参考版本与 SHA-256。
- [评价原始计数](parameter-ablations/ts5-igapr-fixed-margin-sweep/evaluations.csv)、[学习曲线](parameter-ablations/ts5-igapr-fixed-margin-sweep/learning_curves.csv)和[独立终点评价](parameter-ablations/ts5-igapr-fixed-margin-sweep/independent_final.csv)支持复算训练进程和终点表现。

## 自适应 Q-gap 保持

[Adaptive Gap Retention 报告](parameter-ablations/ts5-igapr-adaptive-gap-retention/README.md)对照 `m=0.5*r` 和 `m=min(0.5*r, 0.5)`，各运行两个种子。用[阶段指标](parameter-ablations/ts5-igapr-adaptive-gap-retention/stage_metrics.csv)及[配对差值](parameter-ablations/ts5-igapr-adaptive-gap-retention/paired_by_phase.csv)比较 E 末旧任务胜率与 D/E 学习 AUC。固定 0.5 对照的 `control_run_id` 指向[自生历史组的运行清单](parameter-ablations/ts5-igapr-dynamic-margin/runs.csv)。上节共享历史组的 0.5 是另一批训练。各分支的胜率门控刷新记录见[参考 Q 更新](parameter-ablations/ts5-igapr-adaptive-gap-retention/q_updates.csv)。

## 动态截断与精确参考差对照

早期对照汇集四种截断规则、两个训练种子和八条不同的续训分支。四种规则使用同种子的归档 A 前缀与初始偏好池，从 B 到 E 各训练约 1M 环境步。各组均为单前馈 VDN64、Top-1 两组、`min_gap=0.5`、动作对等权，采用 FT、逐任务探索和胜率门控参考刷新，温度和偏好系数均为 1。令 `r` 为筛选后动作对的归一化参考 Q 差的绝对值。

| 条件 | 截断点 | 报告与数据 |
| --- | --- | --- |
| 固定截断 | `0.5` | [第一批结果](parameter-ablations/ts5-igapr-dynamic-margin/README.md) |
| 统一目标 | `min(0.692, r)` | [第一批结果](parameter-ablations/ts5-igapr-dynamic-margin/README.md) |
| 有上限的动态截断 | `0.5 + 0.5 * min(r - 0.5, 0.5)` | [第一批结果](parameter-ablations/ts5-igapr-dynamic-margin/README.md) |
| 精确历史差异截断 | `r` | [第二批结果](parameter-ablations/ts5-igapr-exact-reference-gap/README.md) |

### 怎样读取动态截断与精确参考差数据

1. 合并[第一批运行清单](parameter-ablations/ts5-igapr-dynamic-margin/runs.csv)与[第二批运行清单](parameter-ablations/ts5-igapr-exact-reference-gap/runs.csv)。第一批有 6 条，含 2 条复用的固定基线。第二批有 2 条新增精确截断运行。以 `run_id` 为唯一键，`baseline_reused` 表示训练来源。
2. 合并[第一批阶段指标](parameter-ablations/ts5-igapr-dynamic-margin/stage_metrics.csv)与[第二批阶段指标](parameter-ablations/ts5-igapr-exact-reference-gap/stage_metrics.csv)，按 `run_id` 关联。用 `seed`、`parent_run_id` 和 `phase` 配对。共享 A 前缀只是一段共同训练历史。Phase 3/4 对应 D/E。E 末的 `old_task_win_pct` 是 A–D 平均胜率。比较胜率和 AUC 的差值时使用百分点。
3. 直接使用[第一批配对差值](parameter-ablations/ts5-igapr-dynamic-margin/paired_by_phase.csv)和[第二批配对差值](parameter-ablations/ts5-igapr-exact-reference-gap/paired_by_phase.csv)。差值都是所列方法减对照。第二批的 `control_run_id` 可在第一批运行清单中查到。每个报告也链接了独立终点评价、逐阶段胜率和实际配置。要复算学习曲线，使用[第一批评价计数](parameter-ablations/ts5-igapr-dynamic-margin/evaluations.csv)和[第二批评价计数](parameter-ablations/ts5-igapr-exact-reference-gap/evaluations.csv)。
4. 用[统一目标校准](parameter-ablations/ts5-igapr-dynamic-margin/margin_calibration.json)和[精确截断同批动作对诊断](parameter-ablations/ts5-igapr-exact-reference-gap/margin_audit.csv)解释作用范围。校准重放固定基线的历史批次，精确截断诊断重放精确组的历史批次。分析精确组阶段末受训练期参考约束的动作对时，选 `reference_timing=stage_end_using_training_reference`，在每条分支和批次内比较 `cutoff_rule`。激活比例为 `active_pairs / valid_pairs`。

先报告两个种子的 E 末旧任务保持与 D/E 学习 AUC，再用 ACC、BWT、FWT 补充。两个种子支持配对描述。离线诊断给出同批截断规则的直接影响，闭环胜率差异还包含训练后续的建池和参考刷新差异。

[Top-1 / ASPR 的 min_gap=1.0 对照](comparisons/ts5-aspr-top1-truncated-gap1/README.md)提供补充背景。它涉及不同的参考筛选条件或偏好方法，使用其原报告的配对口径。

[机器可读实验目录](catalog.json)中的两个条目为 `ts5-igapr-dynamic-margin` 与 `ts5-igapr-exact-reference-gap`。

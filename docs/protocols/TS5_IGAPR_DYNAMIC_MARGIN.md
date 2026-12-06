# TS5-1M IGAPR 逐动作对截断

复用 [固定截断实验](TS5_CPR_TRUNCATED_SOFTPLUS.md) 的两条基线和归档 A 前缀。种子 2222、3535 各运行两个 B–E 续训分支，每阶段 1M 步。两组历次训练内的分组、合法动作对、参考刷新、轨迹采样和逐层等权聚合沿用原协议。参考筛选阈值固定为 0.5，温度和偏好系数均为 1。

- 动态组用 `m = min(0.75, 0.5 + 0.5 * (r - 0.5))`，其中 `r` 是入选动作对的归一化参考差。
- 统一目标组用 `m = min(0.692, r)`。在固定基线的 20 个阶段末批次上，使用该阶段训练时生效的参考 Q，按种子和批次等权拟合激活比例。动态与统一目标的校准激活比例均约为 6.63%。
- 两个分支都在每次计算损失时使用生效参考 Q 导出的截断点。已达标对仍计入分母，偏好梯度为零。

归档评估口径为阶段起点及每 25k 步评价当前任务、阶段末 focus 评价及独立进程复核每任务 128 局。最终配对重点比较 E 末 A–D 胜率和 D/E AUC。独立诊断按参考差区间记录激活、较固定截断新增激活和翻转对数。

代码以固定基线的训练提交为父提交。调度计划、校准和报告位于 Ubuntu 的 `/home/wyh/marl_method_lab/results/ts5_igapr_dynamic_margin_20261203/`。

## Exact Reference-Gap Margin（精确历史差异截断）

配置 `tkpr_cpr_simple_truncated_softplus.margin_mode=exact_reference_gap`。对每个原本入选的动作对，截断点为 `abs(q_ref_i - q_ref_j) / s_ref`，使用当前生效的历史参考 Q 和原有合法动作尺度。截断点随参考刷新重算，采用历史差异本身，无缩放和封顶。入选规则、归一化尺度、Softplus 温度、全局系数和逐层等权聚合沿用原协议。

在线差和参考差在此模式下都先相减再除以同一尺度。这样网络输出与新参考相同时，两者在浮点运算中恰好相等，损失和梯度归零。其他模式的截断定义沿用各自原协议。

候选配置为 `configs/continual/action_preference/ts5/cpr_simple_truncated_softplus/exact_reference_gap_archived_prefix.json`，复用同种子归档 A 前缀。固定基线和先前动态组可作为已有对照。实验关注精确恢复旧间隔增加了多少正排序对的梯度，以及 E 末旧任务保持能否抵消 D/E 新任务学习的潜在代价。

## Adaptive Gap Retention

固定 `min_gap=0.5`。在原截断 Softplus 设置中指定 `margin_mode=proportional` 与 `margin_ratio=0.5`，入选对的截断值为 `0.5 * abs(reference_gap)`。提供 `margin_cap=0.5` 时再取该值与 0.5 的较小值。参考阈值、分组、训练损失聚合、历史池生成及胜率门控刷新使用原实现。

在 TS5-1M 上分别使用种子 2222 和 3535，从同种子归档 A 前缀续训 B–E，各阶段 1M 步。复用原本由分支自生历史的固定 0.5 作为主对照。结果同时提供逐阶段胜率、D/E AUC、配对差值和 128 局每任务的独立终点评价。训练与评价通过 `scripts/prepare_igapr_adaptive_gap_retention.py` 生成计划，由远端统一调度。

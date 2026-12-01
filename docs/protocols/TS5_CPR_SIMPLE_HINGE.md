# TS5-1M CPR-Simple：Softplus / Hinge Margin

2026-12-01授权。Baseline只读复用已完成CPR-Simple Softplus seed2222/3535；仅新增Margin0.25/0.5/1.0 × 两种子共六条训练，不增加其他消融或种子。

## 唯一算法干预

独立方法 `tkpr_cpr_simple_hinge` 复用原 `_full_rank_loss` 的参考合法Q总体标准差归一化（floor0.1）、合法/有效决策掩码、原生Top-K=1动作对、参考min_gap0.5筛选、状态内Pair均值/有效状态均值/有效任务等权归约。仅将Pair惩罚替换为：

`ReLU((margin - signed_normalized_gap) / temperature)`，其中 `signed_normalized_gap=sign(Qref_i-Qref_j)*(Qcurrent_i-Qcurrent_j)/stdref`。

温度保持1，weight1，k1；loss为0的状态仍按原valid Pair定义计入归约。Hinge达到Margin后偏好梯度为0，**不是硬性Q-gap上界**，TD仍可推动Gap更大。原Softplus函数及结果不覆盖。

严格胜率提升后全量重算固定成功轨迹上参考Q的代码 `drivers/continual/memory/cpr_simple.py` 不修改，直接调用同一实现；没有置信度、uncertain mask、switch margin或Anchor。每历史任务8条，成功池最多100；各任务首次自身策略采集后轨迹固定。所有网络、优化器、TD设置、任务顺序、预算、评价、RNG恢复和梯度监控间隔100与Softplus配置相同。六个配置逐字段仅改ID、方法块名并添加Margin。

## 配对执行

TS5 A→B→C→D→E，VDN单FF64，RMSprop、FT replay、逐任务epsilon。各种子与已完成Softplus共享完全相同的A末模型/target/optimizer/counters/RNG与A成功池。只继续B–E各1M，六条新分支名义新增24M步。后续池均按各分支既有机制自身采集，不强行共用后期策略轨迹。

配置位于 `configs/continual/action_preference/ts5/cpr_simple_hinge/{m025,m05,m1}_seed{2222,3535}.json`。独立分支 `experiment/tkpr-cpr-simple-hinge`，执行工作区 `/home/wyh/marl_method_lab_cpr_hinge`。完整计划由 `scripts/prepare_cpr_hinge.py` 写入主仓库 `results/ts5_cpr_simple_hinge_20261201/plan.json`，六训练+六最终128局独立进程复核+一个终态统一报告。默认六槽，实际服从共享调度资源；没有失败重训或增补种子。

## 重点记录与统一口径

- ACC/BWT/FWT、逐任务胜率与各阶段Learning AUC复用原评价计数及定义。AUC为phase_start/periodic/stage_end胜率对实际步数梯形积分并归一化，保留原regular/focus端点块；终点评价复用focus种子，只称独立进程复核。
- 新变体逐更新原生Pair记录当前有符号归一化Gap均值/中位/P90、状态等权均值，参考绝对归一化Gap均值/中位/P90及达到本组Margin的Pair数量/比例。分位数是该次历史任务采样内的Pair分位数；跨更新平均分位数不冒充阶段混合Pair的分位数。诊断no_grad，不改训练梯度或RNG。
- Preference Gradient Norm、Preference/TD Gradient Ratio、Preference Loss沿用原日志；零偏好梯度时余弦缺失，不填0。
- 原Softplus没有保存在线Gap分位数，不能补造。统一Gap比较额外用阶段末已有模型离线评估完整历史轨迹：native_pool和相同Softplus状态集分别输出，不混合。使用该阶段训练期间的参考策略（仅采纳更早边界更新），不使用刚完成边界的新参考。参考Q均明确标记为checkpoint重构。
- 共同状态下其他策略的Q是其在这些状态上的函数评估，不是该组存储的原生池Q。完全复用原生筛选，不增设Pair集合/置信度消融。精确Pair均值、中位/P90、状态均值和0.25/0.5/1三个阈值达标率见checkpoint_pair_gaps.csv；ALL_pair_pooled行的分位数从所有Pair合并后计算。

统一报告由 `scripts/report_cpr_hinge.py` 生成到 `docs/results/parameter-ablations/ts5-cpr-simple-hinge/`，包含逐种子配对CSV、梯度/偏好/采样/Q更新诊断、统一阶段末Gap、训练曲线和保持图。两种子只作描述性比较，不能按loss数值直接比较不同惩罚的优劣或推断普遍最优Margin。

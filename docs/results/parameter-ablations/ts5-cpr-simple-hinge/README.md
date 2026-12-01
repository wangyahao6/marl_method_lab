# TS5-1M · CPR-Simple Softplus / Hinge Margin

Baseline复用已完成的TKPR-CPR-Simple Softplus，新增Margin0.25/0.5/1.0各seed2222/3535，合计六分支。相同A前缀、任务序列、VDN单FF64、B–E各1M、优化器、FT replay、逐任务epsilon、评价和梯度监控。原生K1 Pair筛选min_gap0.5、每历史任务8条、有效任务等权归约、严格胜率提升后重评全部历史Q的机制均不变。

唯一算法变化：Pair惩罚为ReLU((margin−signed_normalized_gap)/temperature)。signed gap按参考Q排序定向，除以参考合法Q总体std（floor0.1），不是当前Q自己的std。Hinge在达到margin后梯度归零，不是Q-gap硬上界；TD仍可能继续增大Gap。训练loss仍先对状态内Pair平均，再有效状态平均，再任务等权。

| 方法 | 完成种子 | ACC (%) | BWT (pp) | FWT (pp) |
| --- | ---: | ---: | ---: | ---: |
| TKPR-CPR-Simple | 2 | 49.53 ± 4.64 | 4.88 ± 3.04 | 19.63 ± 4.83 |
| Hinge-0.25 | 2 | 55.86 ± 1.66 | -0.39 ± 2.49 | 22.36 ± 0.14 |
| Hinge-0.5 | 2 | 57.19 ± 3.76 | -0.10 ± 5.39 | 23.44 ± 2.76 |
| Hinge-1.0 | 2 | 49.92 ± 1.22 | 2.93 ± 1.10 | 20.61 ± 0.41 |

| 方法 | B AUC | C AUC | D AUC | E AUC |
| --- | ---: | ---: | ---: | ---: |
| TKPR-CPR-Simple | 53.57 ± 0.89 | 37.49 ± 1.42 | 16.47 ± 3.59 | 30.68 ± 1.01 |
| Hinge-0.25 | 64.86 ± 1.62 | 42.99 ± 3.58 | 35.79 ± 0.48 | 55.79 ± 1.39 |
| Hinge-0.5 | 62.79 ± 1.72 | 43.05 ± 1.79 | 33.37 ± 1.91 | 52.97 ± 7.25 |
| Hinge-1.0 | 57.52 ± 0.95 | 38.66 ± 1.93 | 28.66 ± 1.15 | 33.18 ± 1.92 |

![训练曲线](learning_curves.png)

![最终保持和AUC](retention_and_auc.png)

![检查点Gap对比](checkpoint_gap_comparison.png)

## Gap及Margin统计口径

新变体逐更新原生历史池记录当前有符号归一化Gap、参考绝对归一化Gap的Pair均值/中位/P90、状态等权均值及达到自身margin的Pair比例。preference_diagnostics.csv中quantile_mean是逐更新分位数的平均，绝不是整个阶段混合Pair的真实分位数。Baseline旧在线日志未记录这些Gap项，留缺失，不伪造或重训。

统一比较使用checkpoint_pair_gaps.csv：在阶段末模型上，对阶段训练期间使用的参考策略重构Q（只采纳该阶段之前的Q更新，不使用本次边界的新参考），完全复用原生合法/有效状态/K1/min_gap筛选。逐任务及ALL_pair_pooled行给出精确Pair均值、中位/P90、状态等权均值及0.25/0.5/1.0三阈值达标率。重构数据明确标注，不当原保存Q快照。

native_pool使用每分支自身初次采集后固定的轨迹；common_softplus_states使用相同Softplus完整历史轨迹，使状态/动作掩码一致，各组参考策略仍按自身门控历史，因此Pair集合可不同。共同状态下其他组的参考Q是该策略在这些状态上的离线函数评估，并非该组当时存储的原生池Q。两口径分开，不混合。所有RNN完整Episode从零隐状态展开，无训练或环境。

ACC/BWT/FWT及各任务胜率在stage_metrics.csv，逐种子新方法减Softplus在paired_by_phase.csv。AUC沿用原实验phase_start/periodic/stage_end梯形积分除实际步数定义（原regular/focus端点块保留）；曲线只作两个种子描述。Preference Gradient Norm及Preference/TD ratio来自同次真实在线更新，沿用间隔100。不同loss数值量纲不同，不能仅凭Hinge Loss小于Softplus判断更优。

只两个种子；未增加其他消融。每分支独立模型/日志/历史池，未覆盖Baseline。最终128局评价复用focus种子，是独立进程复核，不是独立测试集。没有统计显著性或普遍最优Margin结论。完整原始产物保留实验主机。

## 优化日志摘要

| 方法 | 阶段 | Preference Loss | Preference Gradient Norm | Preference/TD Gradient Ratio |
| --- | --- | ---: | ---: | ---: |
| TKPR-CPR-Simple | B | 0.01 ± 0.00 | 0.07 ± 0.01 | 0.06 ± 0.00 |
| TKPR-CPR-Simple | C | 0.02 ± 0.00 | 0.13 ± 0.00 | 0.12 ± 0.01 |
| TKPR-CPR-Simple | D | 0.09 ± 0.02 | 0.21 ± 0.01 | 0.12 ± 0.00 |
| TKPR-CPR-Simple | E | 0.07 ± 0.00 | 0.19 ± 0.02 | 0.16 ± 0.01 |
| Hinge-0.25 | B | 0.00 ± 0.00 | 0.16 ± 0.01 | 0.14 ± 0.01 |
| Hinge-0.25 | C | 0.00 ± 0.00 | 0.20 ± 0.04 | 0.24 ± 0.05 |
| Hinge-0.25 | D | 0.00 ± 0.00 | 0.21 ± 0.03 | 0.25 ± 0.02 |
| Hinge-0.25 | E | 0.00 ± 0.00 | 0.19 ± 0.02 | 0.29 ± 0.03 |
| Hinge-0.5 | B | 0.00 ± 0.00 | 0.17 ± 0.01 | 0.16 ± 0.01 |
| Hinge-0.5 | C | 0.00 ± 0.00 | 0.22 ± 0.04 | 0.25 ± 0.05 |
| Hinge-0.5 | D | 0.01 ± 0.00 | 0.25 ± 0.03 | 0.29 ± 0.01 |
| Hinge-0.5 | E | 0.01 ± 0.00 | 0.22 ± 0.01 | 0.29 ± 0.02 |
| Hinge-1.0 | B | 0.00 ± 0.00 | 0.19 ± 0.01 | 0.17 ± 0.00 |
| Hinge-1.0 | C | 0.01 ± 0.00 | 0.27 ± 0.01 | 0.26 ± 0.00 |
| Hinge-1.0 | D | 0.03 ± 0.00 | 0.34 ± 0.00 | 0.29 ± 0.01 |
| Hinge-1.0 | E | 0.03 ± 0.00 | 0.31 ± 0.01 | 0.29 ± 0.01 |

以上先对每种子的真实训练监控点或实际辅助更新求均值，再对两个训练种子等权汇总均值±样本SD；不把监控点视作独立训练种子。不同Pair惩罚的Loss值不可直接用来判优。

# CPR-Simple：C末参考更新与D阶段偏好漂移（离线）

单TS5顺序、训练种子2222/3535。只读既有模型、成功池和日志；CPU推理，无环境、训练或参数更新。对照为自身策略采集PerTask8。A/B/C每任务全部100条轨迹，按seed/index/length及全部环境数据张量SHA匹配，确认两方法轨迹完全相同，且Simple original_q_values逐元素等于PerTask8静态old_q_values；不按池索引推测来源。

## 数据审计与边界

每方法每种子仅有B/C/D/E阶段末checkpoint。D内25%/50%/75%模型缺失，因此主图仅C末与D末两个实际端点，连接线不是中间测量。CSV还提供B/E模型在同一固定状态与D初目标上的回顾性诊断；这些不是B/E原生训练时的辅助数据或目标。

只有当前success.th，Simple保留original_q_values与Q更新日志。按真实任务门控和checkpoint可还原D初参考；当前池的reference_q_phase若恰为C，使用真实保存Q；若后来被D/E覆盖则只能重构。重构Q与同一模型再计算一致是构造恒等，不能独立证明原C末保存正确。C自身池是新建，不是历史任务刷新。

未保存这四个运行的D期TD ReplayBuffer/TD minibatch。无法在所选checkpoint重算相同TD经验梯度；不拿历史成功轨迹、其他阶段经验或随机数据冒充TD。梯度CSV只提取训练时真实同一次更新监控的Agent TD与加权偏好梯度范数、比值和余弦；跨方法TD minibatch不相同，不能据此作配对因果比较。

## 指标定义

复用batch_episodes、decision_masks、unroll与BasicMAC：每完整Episode从零RNN隐状态展开，obs_last_action和agent_id按原代码构造。合法/live/filled/terminal掩码相同。reference_order用合法参考Q的总体标准差（floor0.1）归一化；Top-1 gap是合法第一与第二动作的归一化差。阈值统计复用full_rank_pairs与原生_topk_actions(k=1)，排除并列差0，绝对归一化差>=min_gap。低Top-1/2 gap不代表没有对远端动作的有效K1约束。

Preference Loss复用topk_preference；先对每状态动作对softplus均值，再对有Pair的状态均值，最后三个历史任务等权。当前Q差按参考Q scale归一化。相等Q时loss一般不为0，不能将loss本身当作违反率。Pair Violation Rate按inverted_gap>=0计，包含当前并列；Top-1 Flip Rate沿用unique reference top-1（confidence>0）的全部决策分母，不受Pair筛选数直接限制。总体CSV的率为任务等权平均，计数为任务总和。

三种集合：D_start_native_pairs冻结每方法D初原生参考及其Pair；common_original_target两方法均使用同一原始参考、方向、scale及Pair；intersection_native_targets固定两原生集合的无序端点交集，但各方法保留自身参考方向/scale，故仍可能目标相反。Top-1 Flip分母按原定义，交集不另行筛Top-1决策；严格同目标比较看common_original_target。

## 更新一致性证据

| seed | task | C门控 | 证据 | 参考来源阶段 | 合法Q最大绝对差 | Top-1一致率 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 2222 | A | False | original_rollout_Q | 0 | 4.17 | 83.76% |
| 2222 | B | True | persisted_last_reference_Q | 2 | 3.34e-06 | 100.00% |
| 2222 | C | None | original_rollout_Q | 2 | 1.43e-06 | 100.00% |
| 3535 | A | True | checkpoint_reconstruction_not_snapshot | 2 | 0 | 100.00% |
| 3535 | B | True | persisted_last_reference_Q | 2 | 3.7e-06 | 100.00% |
| 3535 | C | None | original_rollout_Q | 2 | 1.91e-06 | 100.00% |

一致率沿用原生指标的唯一参考Top-1决策（confidence>0）分母，当前动作取合法argmax。CPU复算与训练GPU存储可能有浮点差异，表中报告实测误差，不人为归零。未通过门控的A旧参考不应要求等于C当前策略。

![Q Gap分布](q_gap_distribution.png)

![D漂移端点](D_drift_endpoints.png)

## 文件与复现

checkpoint_audit.csv、update_consistency.csv、reference_gap_stats.csv（分布摘要与各min_gap的Pair/状态数）、preference_drift.csv（每任务及任务等权汇总）、online_D_gradient_points.csv/summary.csv、source_manifest.json。所有轨迹完整保留，无截断、重采或随机补数据。

复算：`python scripts/analyze_cpr_simple_reference_drift.py --output /tmp/cpr-simple-drift-reexport`（输出目录须不存在）。训练commit及输入文件SHA见manifest；分析随机种子20261130，仅用于初始化随后加载权重的对象，不是新增训练种子。

## 结果与解释

已通过C末更新且仍可直接保存核对的两个B池，合法Q最大绝对误差为3.34e-6/3.70e-6，Top-1一致率100%；3535的A池C末值已被后续更新覆盖，只能重构，不将其零误差作为独立证据。2222的A池未通过门控，参考不等于当前Q是预期行为。

| Seed/Task（C末接受更新） | Top-1 Gap均值 前→后 | 中位数 前→后 | min_gap0.5 Pair数 前→后 |
| --- | ---: | ---: | ---: |
| 2222/B | 0.781→1.054 | 0.637→1.039 | 105890→116146 |
| 3535/A | 0.492→0.905 | 0.349→0.836 | 99007→119963 |
| 3535/B | 0.729→1.061 | 0.559→1.057 | 102110→115422 |

接受更新的参考Gap增大，且0.5阈值下有效Pair增多；不支持“更新使参考Gap普遍变小”的解释。3535/A采用检查点重构，数值精度与直接快照证据应区分。

| 比较口径 | Seed | 方法 | Pair违反率 C→D | Top-1 Flip C→D | Preference Loss C→D |
| --- | --- | --- | ---: | ---: | ---: |
| D_start_native_pairs | 2222 | PerTask8 | 0.10%→0.88% | 10.55%→21.09% | 0.0913→0.0328 |
| D_start_native_pairs | 2222 | CPR-Simple | 0.00%→1.17% | 5.41%→19.74% | 0.1338→0.0464 |
| D_start_native_pairs | 3535 | PerTask8 | 0.07%→0.97% | 11.97%→23.10% | 0.0942→0.0340 |
| D_start_native_pairs | 3535 | CPR-Simple | 0.00%→1.45% | 0.00%→18.23% | 0.1867→0.0577 |
| common_original_target | 2222 | PerTask8 | 0.10%→0.88% | 10.55%→21.09% | 0.0913→0.0328 |
| common_original_target | 2222 | CPR-Simple | 0.10%→1.65% | 10.55%→22.78% | 0.0913→0.0806 |
| common_original_target | 3535 | PerTask8 | 0.07%→0.97% | 11.97%→23.10% | 0.0942→0.0340 |
| common_original_target | 3535 | CPR-Simple | 0.07%→2.11% | 11.97%→25.12% | 0.0942→0.1359 |
| intersection_native_targets | 2222 | PerTask8 | 0.01%→0.74% | 10.55%→21.09% | 0.0890→0.0298 |
| intersection_native_targets | 2222 | CPR-Simple | 0.00%→1.04% | 5.41%→19.74% | 0.1279→0.0428 |
| intersection_native_targets | 3535 | PerTask8 | 0.01%→0.83% | 11.97%→23.10% | 0.0918→0.0303 |
| intersection_native_targets | 3535 | CPR-Simple | 0.00%→1.15% | 0.00%→18.23% | 0.1719→0.0484 |

两种子上，Simple相对其D初原生目标的Flip增量更大、D末Pair违反率更高；相同无序端点交集下违反率差异仍在。使用完全相同的原始参考、方向、scale及Pair时，Simple的D末Flip和Pair违反率也均高于PerTask8，故差异不只是Pair筛选集合不同。

但Simple在D末对自身新参考的绝对Flip率仍低于PerTask8对旧参考的Flip率，不能混用不同参考直接说“绝对漂移处处更大”。原生loss在D内两法都下降，也不能把loss下降解读成没有漂移。总体是单顺序两种子的支持性离线现象，不是更新Q导致遗忘的因果证明；且只有两个D端点，无法识别漂移发生的具体更新时刻。

![真实训练梯度监控](online_D_gradients.png)

| Seed | 方法 | D监控点n | TD范数均值 | 偏好范数均值 | 偏好/TD比均值 | 余弦均值 | 负余弦比例 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2222 | PerTask8 | 142 | 1.8055 | 0.1934 | 0.1447 | 0.1003 | 19.72% |
| 2222 | CPR-Simple | 140 | 2.2408 | 0.2008 | 0.1243 | 0.1065 | 15.71% |
| 3535 | PerTask8 | 141 | 1.6941 | 0.2005 | 0.1525 | 0.0985 | 13.48% |
| 3535 | CPR-Simple | 140 | 2.2278 | 0.2110 | 0.1221 | 0.0968 | 12.86% |

现有在线日志中Simple的偏好/TD范数比更小，但负余弦比例没有增加；不支持“Simple有更强梯度方向冲突”的解释。TD范数更大而偏好范数接近是描述性现象，因参数和TD经验未跨方法匹配，不能直接归因为重评Q。所选checkpoint的TD梯度无法离线复算，见审计缺失项。

## 补充分母与代码核验

已核对两训练commit与当前分析所用损失/Pair构造/掩码/RNN展开/MAC/Agent定义的AST完全一致（code_definition_audit.csv）。固定原始集合及交集下，两方法的有效Pair/状态数逐任务一致；总体loss核验为有效任务等权平均，未按Pair数合并归约。更新一致率与漂移Flip沿用原生“唯一参考Top-1”决策分母；Q更新日志自身的变化率使用全部>=2合法动作决策，不直接与Flip相减。梯度范数比为各真实更新ratio的平均，不是平均范数之比。Gap直方图按A/B/C全部决策状态加权（C是新建池，前后相同）；各接受更新任务的分布单独列在CSV和表格。

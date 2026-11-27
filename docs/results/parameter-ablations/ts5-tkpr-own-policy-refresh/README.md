# TS5-1M · Own-policy PerTask8 vs WinRefresh

新训练完成 4/4；最终独立进程评价 20/20。

两新方法使用相同seed2222/3535与A前缀。B/C/D/E池由各分支自身任务结束策略采集（含rollout参考Q），每任务8条，K1损失、min_gap0.5、权重1与任务等权归约不变。PerTask8不再更新旧池；WinRefresh仅在当前胜率严格超过现池采集时记录的胜率时重新采集最多100成功轨迹并全量替换，不保留旧轨迹，零成功则保留旧池及旧胜率基准。两者梯度监控间隔100。原fixed-FT-history PerTask8试验已停止，不作为完成结果。旧原生K1仅作历史参照：其B/C/D轨迹来自FT参考，故与新PerTask8同时有采样量和数据来源差异，不能作纯预算因果比较。

A为共享前缀引用，不是新增训练。Learning AUC沿用原生基准定义：phase_start、periodic和stage_end的胜率对实际步数梯形积分并归一化；保留不同评价块的原始wins/episodes，不与其他AUC定义混用。ACC/BWT/FWT按现有口径。最终128局独立进程复核沿用focus种子，不称独立测试集。

| 方法 | 指标 | n | 均值 | 样本SD |
| --- | --- | ---: | ---: | ---: |
| TKPR-K1-native | acc_pct | 2 | 55.000 | 1.5467960838455728 |
| TKPR-K1-native | bwt_pp | 2 | 7.129 | 6.4910192804233855 |
| TKPR-K1-native | fwt_pp | 2 | 18.945 | 1.6572815184059708 |
| TKPR-K1-native | learning_auc_pct | 2 | 39.954 | 3.0164473450406666 |
| TKPR-K1-native | A_win_pct | 2 | 27.734 | 0.5524271728019903 |
| TKPR-K1-native | B_win_pct | 2 | 78.125 | 1.1048543456039805 |
| TKPR-K1-native | C_win_pct | 2 | 61.328 | 7.181553246425874 |
| TKPR-K1-native | D_win_pct | 2 | 47.266 | 1.6572815184059708 |
| TKPR-K1-native | E_win_pct | 2 | 60.547 | 0.5524271728019903 |
| TKPR-K1-PerTask8 | acc_pct | 2 | 49.688 | 0.8838834764831894 |
| TKPR-K1-PerTask8 | bwt_pp | 2 | 1.953 | 1.6572815184059708 |
| TKPR-K1-PerTask8 | fwt_pp | 2 | 17.676 | 4.833737762017415 |
| TKPR-K1-PerTask8 | learning_auc_pct | 2 | 32.582 | 2.0635087543708392 |
| TKPR-K1-PerTask8 | A_win_pct | 2 | 26.562 | 0.0 |
| TKPR-K1-PerTask8 | B_win_pct | 2 | 79.297 | 3.866990209613932 |
| TKPR-K1-PerTask8 | C_win_pct | 2 | 57.031 | 8.838834764831844 |
| TKPR-K1-PerTask8 | D_win_pct | 2 | 38.281 | 2.209708691207961 |
| TKPR-K1-PerTask8 | E_win_pct | 2 | 47.266 | 6.076698900821893 |
| TKPR-WinRefresh | acc_pct | 2 | 46.953 | 3.646019340493136 |
| TKPR-WinRefresh | bwt_pp | 2 | 3.223 | 0.6905339660024878 |
| TKPR-WinRefresh | fwt_pp | 2 | 18.164 | 4.695630968816917 |
| TKPR-WinRefresh | learning_auc_pct | 2 | 28.789 | 2.9799049759224423 |
| TKPR-WinRefresh | A_win_pct | 2 | 28.516 | 1.6572815184059708 |
| TKPR-WinRefresh | B_win_pct | 2 | 77.344 | 3.3145630368119416 |
| TKPR-WinRefresh | C_win_pct | 2 | 56.250 | 2.209708691207961 |
| TKPR-WinRefresh | D_win_pct | 2 | 30.469 | 3.3145630368119416 |
| TKPR-WinRefresh | E_win_pct | 2 | 42.188 | 11.048543456039805 |

配对差值及对照类型见paired_by_phase.csv的method/control/comparison_kind字段；各任务AUC与最终胜率见stage_metrics.csv，采样总量和逐任务分配见sampling_budget.csv。诊断含重复采样，不能当独立种子。两个种子不足以证明普遍收益。模型、完整Replay、轨迹与原始日志保留实验主机；不修改原始对照数据。

![Learning curves](learning_curves.png)

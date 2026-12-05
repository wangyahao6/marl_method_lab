# TS5-1M IGAPR 精确历史差异截断

新增训练完成 2/2 条，共 7,999,995 环境步。10 个独立终点评价均与阶段末同种子、同局编号的逐局结果一致。

复用固定 0.5 和有上限动态截断结果。新增两条续训共享各自种子的归档 A 前缀和偏好池。精确截断点为入选动作对的归一化参考 Q 差的绝对值，随胜率门控的参考刷新更新。各组的 min_gap 均为 0.5，入选动作对等权。

| 方法 | 种子 | 最终 ACC % | BWT pp | FWT pp | E 末 A–D 胜率 % | D AUC % | E AUC % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Truncated Softplus-0.5 | 2222 | 59.38 | 4.10 | 22.07 | 53.52 | 33.32 | 59.39 |
| Truncated Softplus-0.5 | 3535 | 58.28 | 0.59 | 24.61 | 54.30 | 38.99 | 62.22 |
| Dynamic margin | 2222 | 57.03 | 2.73 | 16.02 | 51.76 | 38.79 | 55.66 |
| Dynamic margin | 3535 | 57.50 | 1.95 | 19.14 | 52.93 | 36.82 | 53.01 |
| Exact Reference-Gap Margin | 2222 | 49.53 | -0.20 | 20.31 | 47.66 | 28.96 | 46.34 |
| Exact Reference-Gap Margin | 3535 | 54.06 | 1.76 | 23.24 | 50.98 | 29.34 | 41.88 |

| 方法 | 对照 | 种子 | ΔA–D 胜率 pp | ΔD AUC pp | ΔE AUC pp |
| --- | --- | ---: | ---: | ---: | ---: |
| Exact Reference-Gap Margin | Truncated Softplus-0.5 | 2222 | -5.86 | -4.35 | -13.05 |
| Exact Reference-Gap Margin | Dynamic margin | 2222 | -4.10 | -9.82 | -9.33 |
| Exact Reference-Gap Margin | Truncated Softplus-0.5 | 3535 | -3.32 | -9.65 | -20.33 |
| Exact Reference-Gap Margin | Dynamic margin | 3535 | -1.95 | -7.47 | -11.13 |

这两个种子上，精确截断相对两种对照的 E 末 A–D 平均胜率和 D/E 学习 AUC 均下降。用精确组阶段末模型与该阶段训练使用的参考 Q 离线重算，在同一批动作对上，精确截断的激活率为 6.93%／7.49%，固定 0.5 为 1.76%／1.96%（2222／3535）。相对固定规则新增激活的动作对均仍正确排序。离线激活率用于解释损失作用范围，训练分支后续的轨迹和参考可能不同。

独立评价沿用阶段末 focus 种子与每任务 128 局。新增训练表只收录两条精确截断运行，配对表的 control_run_id 指向[上一批运行清单](../ts5-igapr-dynamic-margin/runs.csv)。训练源码为 [921444f](https://github.com/wangyahao6/marl_method_lab/commit/921444f0dbe6d3469c22cedd38dcbf667048d4f0)。

[逐阶段胜率](stage_metrics.csv) · [配对差值](paired_by_phase.csv) · [独立终点评价](independent_final.csv) · [动作对诊断](margin_audit.csv) · [参考更新](q_updates.csv)

![学习曲线](learning_curves.png)

[四种截断规则的数据入口与分析口径](../../ts5-truncation-analysis.md)

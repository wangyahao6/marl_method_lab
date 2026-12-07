# TS5-1M IGAPR Adaptive Gap Retention

两种比例保持规则在两个种子上均提高了 D 学习 AUC。到 E 阶段，有上限版的 E 学习 AUC 和 E 末旧任务平均胜率均下降，无上限版的两项差异随种子变号。

新增训练完成 4/4 条，共 16,000,080 环境步。20 个独立终点评价均与阶段末相同种子、相同局号的结果逐局匹配。

无上限组取 m=0.5r，有上限组取 m=min(0.5r,0.5)。各组共享同种子的归档 A 前缀，B–E 保留各自策略建池及严格胜率门控参考刷新。动作对筛选 min_gap=0.5，入选对等权。

| 方法 | 种子 | 最终 ACC % | BWT pp | FWT pp | E 末 A–D 胜率 % | D AUC % | E AUC % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Truncated Softplus-0.5 | 2222 | 59.38 | 4.10 | 22.07 | 53.52 | 33.32 | 59.39 |
| Truncated Softplus-0.5 | 3535 | 58.28 | 0.59 | 24.61 | 54.30 | 38.99 | 62.22 |
| Adaptive Gap Retention capped | 2222 | 57.19 | 1.37 | 23.63 | 53.12 | 44.49 | 58.42 |
| Adaptive Gap Retention capped | 3535 | 56.25 | 0.78 | 21.68 | 51.37 | 40.78 | 58.29 |
| Adaptive Gap Retention uncapped | 2222 | 54.53 | -1.37 | 20.90 | 50.00 | 43.35 | 61.84 |
| Adaptive Gap Retention uncapped | 3535 | 59.38 | -0.20 | 16.21 | 56.05 | 40.24 | 51.80 |

| 方法 | 对照 | 种子 | ΔA–D 胜率 pp | ΔD AUC pp | ΔE AUC pp |
| --- | --- | ---: | ---: | ---: | ---: |
| Adaptive Gap Retention capped | Truncated Softplus-0.5 | 2222 | -0.39 | +11.17 | -0.98 |
| Adaptive Gap Retention capped | Truncated Softplus-0.5 | 3535 | -2.93 | +1.79 | -3.93 |
| Adaptive Gap Retention uncapped | Truncated Softplus-0.5 | 2222 | -3.52 | +10.03 | +2.45 |
| Adaptive Gap Retention uncapped | Adaptive Gap Retention capped | 2222 | -3.12 | -1.14 | +3.43 |
| Adaptive Gap Retention uncapped | Truncated Softplus-0.5 | 3535 | +1.76 | +1.25 | -10.41 |
| Adaptive Gap Retention uncapped | Adaptive Gap Retention capped | 3535 | +4.69 | -0.54 | -6.49 |

固定 0.5 对照来自同前缀、同自生历史与胜率门控刷新协议的两条归档分支。用 control_run_id 关联[对照运行清单](../ts5-igapr-dynamic-margin/runs.csv)。由于后续轨迹与参考随各分支策略演变，训练终点差异包含这些变化。两个种子用于配对描述。独立评价沿用阶段末评价种子块和每任务 128 局。

[逐阶段胜率](stage_metrics.csv) · [配对差值](paired_by_phase.csv) · [独立终点评价](independent_final.csv) · [在线偏好诊断](preference_diagnostics.csv) · [参考更新](q_updates.csv)

![学习曲线](learning_curves.png)

[运行清单与实际配置](runs.csv) · [截断点系列分析入口](../../ts5-truncation-analysis.md) · [实际训练源码](https://github.com/wangyahao6/marl_method_lab/commit/6a2f5ae0db7fb77f82df07234f6df6b401b4ab7c)

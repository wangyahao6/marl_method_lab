# TS5-1M · ASPR-Pairwise 与 FRPR

TS5-1M 采用 S → Z → C → 2S3Z → 2Z3C。每阶段名义 1M 环境步，完整回合后切换。2222、3535 分别共享此前 TS5-1M 实验的 S 完整前缀及同一份成功历史。新增十条 Z–E 分支，后续各分支用本身阶段末策略采集成功轨迹和旧 Q。复用已归档的两条原生 K1 gap=1.0 运行。[K1 归档](https://github.com/wangyahao6/marl_method_lab/blob/0cfbb5871df601d26b79e928b30bf959c22ef6ba/docs/results/parameter-ablations/ts5-native-tkpr-k1-own-gap/README.md)

| 方法 | 候选范围 | Good/Bad 阈值 | 动作对 min_gap |
| --- | --- | ---: | ---: |
| TKPR-K1 | 严格旧排序的 Top-1 对 | — | 1.0 |
| ASPR-Pairwise | Good–Bad 跨集合对 | 1.0 | 0.0 |
| ASPR-Pairwise-Gap | Good–Bad 跨集合对 | 1.0 | 1.0 |
| FRPR | 所有合法严格排序对 | — | 1.0 |
| FRPR-Gap2 | 所有合法严格排序对 | — | 2.0 |
| ASPR-Pairwise-Gap2 | Good–Bad 跨集合对 | 1.0 | 2.0 |

Good 使用 `(Qmax − Qold(a)) / max(std_legal(Qold), 0.1) < good_gap`。分母为合法动作旧 Q 的总体标准差。二次筛选基于两动作的标准化旧 Q 差绝对值，采用大于等于条件。ASPR 把冻结旧 Q 派生的 Boolean 掩码传入原生跨集合 Pairwise Ranking Loss。FRPR 使用原生全排序损失。

六条训练由 8ba02fe 的固定版本派生，只加入显式标准化分组与这两种方法的完整共享前缀入口。仍使用 VDN 单前馈层宽度 64、RMSprop、FT TD 回放、每任务 ε 退火、损失权重 1、温度 1、旧 Q 缩放下限 0.1。偏好批量仍为跨历史任务总计 8 局。沿用原协议每 25k 常规评价与阶段末焦点评价，另外各做一次 128 局最终进程复核。

两条 FRPR-Gap2 是补充实验，沿用 FRPR 的配置并将 min_gap 改为 2.0。

ASPR-Pairwise-Gap2 复用 1.0 的分组阈值，只将跨集合对的二次筛选提高到 2.0。

## 结果

12 条分支及最终进程复核齐全。新增训练版本为 `068760d8df1b8d1302b63dbd57e4366e191e0bd6`，K1 版本为 `8ba02fe065e89cce0044abee78999b4ad3b0a971`。

| 方法 | ACC % | BWT pp | FWT pp | Z–E 平均 AUC % |
| --- | --- | --- | --- | --- |
| TKPR-K1 | 51.56 | 4.39 | 19.43 | 39.35 |
| ASPR-Pairwise | 45.39 | 3.42 | 15.43 | 28.37 |
| ASPR-Pairwise-Gap | 52.11 | 2.93 | 16.21 | 37.20 |
| FRPR | 45.78 | 0.00 | 14.45 | 35.51 |
| FRPR-Gap2 | 46.80 | -7.42 | 16.70 | 42.95 |
| ASPR-Pairwise-Gap2 | 46.88 | -6.35 | 18.07 | 40.89 |

![性能](performance.png)

![分阶段 Learning AUC](stage_auc.png)

## 共享 S 历史上的最终检查点机制

有效覆盖为至少保留一对的决策比例，分组覆盖为同时存在 Good 和 Bad 的比例。分母为存活且至少两个动作合法的历史决策。当前 Q 反向或打平计为违反。方法候选按各自的动作对范围取严格旧排序，统一候选则使用全合法严格旧排序。每个种子内先汇总计数和比例，再按种子等权。

| 方法 | 候选对 | 保留对 | 保留率 | 有效覆盖 | 全合法违反率 | 方法候选违反率 | 保留对违反率 | 对/决策 | Good 大小 | Bad 大小 | 分组覆盖 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TKPR-K1 | 126049.00 | 65414.00 | 51.948% | 86.143% | 18.396% | 7.280% | 0.009% | 2.96 | — | — | — |
| ASPR-Pairwise | 178082.00 | 178082.00 | 100.000% | 86.143% | 12.260% | 0.772% | 0.772% | 8.06 | 3.74 | 2.96 | 86.143% |
| ASPR-Pairwise-Gap | 178082.00 | 105652.00 | 59.361% | 86.143% | 16.209% | 5.515% | 0.065% | 4.78 | 3.74 | 2.96 | 86.143% |
| FRPR | 439436.50 | 115606.50 | 26.322% | 86.143% | 16.017% | 16.017% | 0.072% | 5.23 | — | — | — |
| FRPR-Gap2 | 439436.50 | 20551.00 | 4.695% | 32.754% | 23.269% | 23.269% | 0.000% | 0.93 | — | — | — |
| ASPR-Pairwise-Gap2 | 178082.00 | 20351.50 | 11.465% | 32.754% | 23.397% | 12.536% | 0.000% | 0.92 | 3.74 | 2.96 | 86.143% |

![共享 S 机制](shared_s_mechanism.png)

## 配对对照

- FRPR 相对 TKPR-K1 的同种子差值（百分点）为 2222 的 ACC -7.34、BWT -3.12、FWT -8.79、新任务 AUC -0.05，3535 的 ACC -4.22、BWT -5.66、FWT -1.17、新任务 AUC -7.65。
- ASPR-Pairwise-Gap 相对 FRPR 的同种子差值（百分点）为 2222 的 ACC +10.94、BWT +6.25、FWT +4.49、新任务 AUC +3.63，3535 的 ACC +1.72、BWT -0.39、FWT -0.98、新任务 AUC -0.24。
- ASPR-Pairwise-Gap 相对 ASPR-Pairwise 的同种子差值（百分点）为 2222 的 ACC +8.12、BWT -0.78、FWT +0.98、新任务 AUC +11.98，3535 的 ACC +5.31、BWT -0.20、FWT +0.59、新任务 AUC +5.68。
- FRPR-Gap2 相对 FRPR 的同种子差值（百分点）为 2222 的 ACC +4.38、BWT -6.25、FWT +1.76、新任务 AUC +8.22，3535 的 ACC -2.34、BWT -8.59、FWT +2.73、新任务 AUC +6.67。
- ASPR-Pairwise-Gap2 相对 ASPR-Pairwise-Gap 的同种子差值（百分点）为 2222 的 ACC -8.44、BWT -11.13、FWT -0.78、新任务 AUC +2.59，3535 的 ACC -2.03、BWT -7.42、FWT +4.49、新任务 AUC +4.78。
- ASPR-Pairwise-Gap2 相对 FRPR-Gap2 的同种子差值（百分点）为 2222 的 ACC -1.88、BWT +1.37、FWT +1.95、新任务 AUC -2.00，3535 的 ACC +2.03、BWT +0.78、FWT +0.78、新任务 AUC -2.13。

同一共享 S 池提供固定轨迹和旧 Q。Z 起各组的轨迹及旧 Q 随策略变化。保留对违反率随各方法的筛选分母而变化。两个种子只支持描述本次配对变化。

## 数据

- [运行与配置](runs.csv)、[逐阶段结果](stage_metrics.csv)、[阶段均值](stage_means.csv)、[最终逐种子](final_seed.csv)、[最终均值](final_means.csv)、[同种子差值](paired.csv)。

- [逐阶段检查点诊断](checkpoint_preference.csv)、[机制逐种子](mechanism_seed.csv)、[机制均值](mechanism_means.csv)、[实际采样计数](training_pairs.csv)、[历史来源](memory_provenance.csv)。

- [评价计数](evaluations.csv)、[最终复核](independent_final.csv)、[调度计划](plan.json)、[原始数据指纹](source_manifest.json)。

[调度尝试及退出记录](scheduler_attempts.json)保留本批训练、评价及汇总的状态、时间和日志位置。

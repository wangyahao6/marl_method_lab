# TS5-1M · ASPR-Pairwise 与 FRPR

TS5-1M 采用 S → Z → C → 2S3Z → 2Z3C。每阶段名义 1M 环境步，完整回合后切换。2222、3535 分别共享此前 TS5-1M 实验的 S 完整前缀及同一份成功历史。新增六条 Z–E 分支，后续各分支用本身阶段末策略采集成功轨迹和旧 Q。复用已归档的两条原生 K1 gap=1.0 运行。[K1 归档](https://github.com/wangyahao6/marl_method_lab/blob/0cfbb5871df601d26b79e928b30bf959c22ef6ba/docs/results/parameter-ablations/ts5-native-tkpr-k1-own-gap/README.md)

| 方法 | 候选范围 | Good/Bad 阈值 | 动作对 min_gap |
| --- | --- | ---: | ---: |
| TKPR-K1 | 严格旧排序的 Top-1 对 | — | 1.0 |
| ASPR-Pairwise | Good–Bad 跨集合对 | 1.0 | 0.0 |
| ASPR-Pairwise-Gap | Good–Bad 跨集合对 | 1.0 | 1.0 |
| FRPR | 所有合法严格排序对 | — | 1.0 |

Good 使用 `(Qmax − Qold(a)) / max(std_legal(Qold), 0.1) < good_gap`。分母为合法动作旧 Q 的总体标准差。二次筛选基于两动作的标准化旧 Q 差绝对值，采用大于等于条件。ASPR 把冻结旧 Q 派生的 Boolean 掩码传入原生跨集合 Pairwise Ranking Loss。FRPR 使用原生全排序损失。

六条训练由 8ba02fe 的固定版本派生，只加入显式标准化分组与这两种方法的完整共享前缀入口。仍使用 VDN 单前馈层宽度 64、RMSprop、FT TD 回放、每任务 ε 退火、损失权重 1、温度 1、旧 Q 缩放下限 0.1。偏好批量仍为跨历史任务总计 8 局。沿用原协议每 25k 常规评价与阶段末焦点评价，另外各做一次 128 局最终进程复核。

## 结果

训练与评估完成后归档逐阶段 ACC、BWT、FWT、Learning AUC，重放历史池测量动作对与覆盖率。各方法在共享 S 的历史上另用同一全合法严格排序候选集计算违反率，以支持跨方法比较。Good/Bad 大小和分组状态覆盖仅属于两个 ASPR 分支。原始产物位于 Ubuntu 的 `/home/wyh/marl_method_lab/runs/`，批次记录位于 `/home/wyh/marl_method_lab/results/ts5_aspr_pairwise_frpr_20261130/`。

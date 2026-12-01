# TS5-1M · ASPR-Pairwise 二次 min-gap 2.0 补充

从[现有五组对照](../ts5-aspr-pairwise-frpr-gap2/README.md)扩展两条 ASPR-Pairwise-Gap 分支，训练种子为 2222、3535。Good/Bad 仍使用标准化 `good_gap=1.0`，仅将跨集合动作对的二次 `min_gap` 从 1.0 提高至 2.0。复用各自的 S 完整前缀和成功池，Z 起由分支自己的阶段末策略采集。沿用固定训练版本 `068760d`。

补充结果将与原五组统一汇总，给出相对 ASPR-Pairwise-Gap 1.0 的同种子差值。原始产物位于 Ubuntu 批次 `ts5_aspr_pairwise_gap2_20261201`。训练结果待调度完成后核验。

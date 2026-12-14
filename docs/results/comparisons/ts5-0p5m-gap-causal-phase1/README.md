# TS5-0.5M · Gap 因果对照、任务泛化与快速适应（Phase 1）

检验 `IGAPR (min_gap=0.5)` 对未见任务泛化的增益究竟来自大 gap 动作对携带跨任务通用知识，还是仅来自约束数量减少（稀疏效应）。基于同提交 [experiment/gap-generalization-phase12](https://github.com/wangyahao6/marl_method_lab/tree/experiment/gap-generalization-phase12)（[`f830998`](https://github.com/wangyahao6/marl_method_lab/commit/f83099888001a19f6420341b62bbfb3eb8e91066)）新建共享前缀 `Prefix-A`，严格配对比较 `M1 (gap≥0.5)`、`M2 (gap≥0)`、`M3 (Random-Matched)` 与 `M4 (Small-Gap-Matched)`，并对照 [Phase 0](../../behavioral-analysis/ts5-0p5m-unseen-zeroshot-phase0/README.md) 的 `Init`、`M5 (VDN-FT)`、`M6 (VDN-ER)`。

## 主要结果（TS5 E 末，6 个未见逻辑任务、128 局/任务）

| 方法 | 已见 ACC (%) | 已见 BWT (pp) | 未见 All Zero-shot (%) | `U_1S2Z2C` B1 AUC200 / AUC500 / 终点 (%) |
| --- | ---: | ---: | ---: | ---: |
| **M1: IGAPR (gap≥0.5)** | **47.34** | +4.59 | **41.54** (42.71 / 40.36) | **33.60 / 43.59 / 60.94** |
| **M2: IGAPR (gap≥0)** | 43.83 | **+5.08** | 37.70 (37.50 / 37.89) | 27.34 / 39.78 / 60.16 |
| **M3: Random-Matched** | 41.72 | +2.73 | 37.57 (35.68 / 39.45) | 31.15 / 39.99 / 57.42 |
| **M4: Small-Gap-Matched** | 38.44 | +3.22 | 35.42 (37.50 / 33.33) | 29.69 / 40.99 / 58.59 |
| **M5: VDN-FT** (Phase 0 ref) | 21.09 | −25.78 | 30.73 (29.69 / 31.77) | 30.56 / 37.68 / 49.22 |
| **M6: VDN-ER** (Phase 0 ref) | 35.00 | −6.05 | 28.45 (28.91 / 27.99) | 26.56 / 40.71 / 55.08 |

- **排除稀疏假说**：在相同约束预算下，`M1` 相对 `M3 (Random-Matched)` 未见 Zero-shot 高 **+3.97 pp**（双种子均高），相对 `M4 (Small-Gap-Matched)` 高 **+6.12 pp**（双种子均高），且在 `U_1S2Z2C` 纯初始化微调（B1）三项指标全部领先；在逆风非镜像 `U_asym_3mix_fwd` 上，所有方法 500k 步纯 FT 均 ≤ 3.05% AUC。
- **梯度冲突诊断**：等预算下 `M4` 的偏好梯度范数是 `M1` 的约 3.4 倍（`0.555/0.486` vs `0.135/0.159`），大 gap 筛选天然避开了高翻转率与强冲突小 gap 对。

## 文件

- [运行清单](runs.csv) · [分级 Zero-shot 图](phase1_zeroshot_by_level.png) · [B1 适应曲线](phase1_b1_curves.png) · [Pareto 图](phase1_pareto.png)
- [分级汇总](summary_by_level.csv) · [Pareto 表](phase1_pareto.csv) · [主序列保持](phase1_main_retention.csv) · [B1 适应明细](phase1_b1_adaptation.csv) · [机制诊断](phase1_diagnostics.csv) · [逐任务评估](evaluations_logical.csv) · [汇总 JSON](summary.json)

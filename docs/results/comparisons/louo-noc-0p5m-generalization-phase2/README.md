# LOUO-NoC · 零重叠兵种泛化与 B1/B2 适应（Phase 2）

在四阶段序列 `A(5S) → B(5Z) → D(2S3Z) → C(5C)` 上验证无共同单位的跨兵种泛化能力：前三阶段（共 1.5M 步）**完全隐藏 Colossus**，在 `D` 末评估向零单位重叠任务 `C(5C)` 及含 Colossus 组合任务（`U_2Z3C`、`U_2S3C`、`U_1S2Z2C`）的 Zero-shot 泛化，并在第 4 阶段（B2 在线持续学习）与独立加载 `D` 末权重的纯 FT 微调（B1）下测试向 `5C` 的适应速度。代码分支 [experiment/gap-generalization-phase12](https://github.com/wangyahao6/marl_method_lab/tree/experiment/gap-generalization-phase12)（[`f830998`](https://github.com/wangyahao6/marl_method_lab/commit/f83099888001a19f6420341b62bbfb3eb8e91066)），复用同前缀 `phase12_shared_prefix_a`。

## 主要结果（两种子 `2222`/`3535` 均值）

| 方法 | D 末 ACC (%) | 零暴露 4 任务 Zero-shot (%) | `C(5C)` 零重叠 Zero-shot (%) | B2 在线 `5C` AUC200 / 终点 (%) | `C` 后旧任务 `A/B/D` (%) | B1 纯 FT `5C` AUC500 / 终点 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **M1: IGAPR (gap≥0.5)** | **45.96** | **30.86** | 27.73 | **31.64** / 42.19 | 43.49 | 35.38 / 52.73 |
| **M2: IGAPR (gap≥0)** | 42.45 | 26.27 | 16.80 | 27.24 / **54.30** | **43.62** | 33.96 / 50.78 |
| **M3: Random-Matched** | 37.76 | 30.08 | **28.91** | 25.97 / 46.09 | 40.89 | 39.23 / 51.95 |
| **M4: Small-Gap-Matched** | 34.77 | 24.51 | 23.83 | 27.15 / 38.28 | 38.93 | 35.73 / 52.73 |
| **M5: VDN-FT** | 29.69 | 24.12 | 19.53 | 26.56 / **54.30** | 0.39 | **41.81** / 50.78 |
| **M6: VDN-ER** | 33.59 | 26.27 | 25.78 | 30.17 / 53.12 | 18.62 | 35.84 / **53.91** |

- 在未见过 Colossus 的 `D` 末，`M1` 取得最高的已见 ACC（`45.96%`）和最高的 4 任务总均 Zero-shot（`30.86%`），但与 `M3`（`30.08%`）接近且两种子交叉；在线学 `5C`（B2）时 `M1` 前 200k 学习面积最优（`31.64%`）且旧任务维持 `43.49%`（`VDN-FT` 降至 `0.39%`）。
- 边界发现：关掉偏好约束纯微调从未见过的新兵种 `5C`（B1）时，`VDN-FT`（`41.81%`）与 `M3`（`39.23%`）前期上升快于 `M1`（`35.38%`），说明面对全新单位类型，大 gap 约束主要提供更好的零样本起点与旧任务防崩溃，并不加速新兵种的纯 FT 微调。

## 文件

- [运行清单](runs.csv) · [零暴露 Zero-shot 图](phase2_louo_zeroshot.png) · [5C 的 B1/B2 适应曲线图](phase2_b1_b2_5c_curves.png)
- [Post-D Zero-shot 表](summary_post_D.csv) · [主序列与 B2 表](phase2_main_and_b2.csv) · [B1 5C 适应表](phase2_b1_5c.csv) · [机制诊断](phase2_diagnostics.csv) · [全阶段 Zero-shot](evaluations_zeroshot.csv) · [汇总 JSON](summary.json)

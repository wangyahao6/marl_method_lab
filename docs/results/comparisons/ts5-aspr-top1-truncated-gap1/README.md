# TS5-1M · ASPR Power-2 与 IGAPR Top-1 的截断 Softplus 对照

2026-12-04 完成。两种方法在训练种子 2222、3535 上各运行一条。任务顺序为 S → Z → C → 2S3Z → 2Z3C，每阶段名义 1M。复用各自的 A 前缀，实际新增 16,000,004 环境步。四条新训练和最终独立进程复核全部完成。四条新增运行的 20 个最终任务评价点逐局匹配训练末评估的种子、局号和胜负。

| 设置 | ASPR-Pairwise-Gap Power-2 | IGAPR Top-1 等权 |
| --- | --- | --- |
| 动作对 | 标准化 `good_gap=1.0` 划分 Good/Bad，筛跨组对 | Top-1 对其余合法动作 |
| 参考 Q 间隔下限 | 1.0 | 1.0 |
| 状态权重 | 标准化参考 Top-1–Top-2 差平方，批内有效决策均值为 1 | 有效决策等权 |
| 自身历史对照 | ASPR Power-2 + Hinge-0.5，其余配置匹配 | 截断 Softplus-0.5，参考 `min_gap=0.5` |

两组均为单前馈 VDN64、RMSprop、FT TD 回放、逐任务 ε。截断 Softplus 的当前 Q 间隔目标为 0.5，温度和偏好系数均为 1。每次偏好回放从每个旧任务抽 8 条轨迹。旧任务阶段末胜率严格刷新池的记录时，CPR-Simple 重算该任务固定成功池的参考 Q。B 起各分支按自身策略建立历史池。

## 最终结果

| 方法 | seed | ACC % | BWT pp | FWT pp | B–E 学习 AUC % |
| --- | ---: | ---: | ---: | ---: | ---: |
| ASPR Power-2，截断 Softplus | 2222 | 53.12 | −0.39 | 21.88 | 49.82 |
| ASPR Power-2，截断 Softplus | 3535 | 52.03 | −7.23 | 23.63 | 51.14 |
| IGAPR Top-1，截断 Softplus | 2222 | 55.94 | +1.56 | 19.53 | 49.76 |
| IGAPR Top-1，截断 Softplus | 3535 | 59.38 | +0.78 | 20.31 | 52.01 |

| 同种子配对，两种子均值 | ΔACC pp | ΔBWT pp | ΔFWT pp | ΔAUC pp |
| --- | ---: | ---: | ---: | ---: |
| ASPR Power-2 截断 Softplus 减原 Hinge | −5.55 | −5.08 | +0.78 | −1.76 |
| IGAPR Top-1 gap 1.0 减 gap 0.5 | −1.17 | −1.17 | −3.42 | −0.09 |
| ASPR Power-2 减 IGAPR Top-1，两组均用截断 Softplus | −5.08 | −4.98 | +2.83 | −0.40 |

直接比较中，等权 Top-1 在两个种子的最终 ACC 和 BWT 均更高。ASPR 改用截断 Softplus 后，两个种子的 ACC、BWT 和 AUC 均低于各自的 Hinge 对照。Top-1 提高参考阈值后，FWT 两种子均下降，最终 ACC 的变化随种子改变。进入后续训练的参考 Q 刷新在 ASPR 的 2222、3535 各 1 次，Top-1 分别 0、1 次。E 末写入历史池的更新可从日志单独查看。

学习 AUC 统一用阶段开始和周期评估积分，最后一个周期值延续至阶段末。两组沿用各自既有的 A 归档路径和恢复方式，同种子 A 模型、优化器文件及成功轨迹池 SHA-256 一致。方法间比较涉及动作对规则和状态权重的联合变化。结论基于两种子及本任务顺序。

## 数据和源码

[运行及配置](runs.csv) · [终态和学习 AUC](final_metrics.csv) · [阶段指标](stage_metrics.csv) · [原始评估计数](evaluations.csv) · [独立进程复核](independent_final.csv) · [各自同种子对照](paired_controls.csv) · [ASPR 减 Top-1](paired_aspr_minus_top1.csv) · [参考 Q 更新](reference_q_updates.csv)

ASPR 实际训练提交为 `61cfa11`，Top-1 为 `995efaf`。在[来源清单](source_manifest.json)所列基线版本上解压并应用对应训练补丁即可恢复实验所用的训练源文件和协议。[ASPR 训练补丁](aspr_training.patch.gz) · [Top-1 训练补丁](top1_training.patch.gz)

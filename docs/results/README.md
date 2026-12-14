# 实验结果

这里保存 MARL Method Lab 已核对并公开的实验。自动分析从[机器可读索引](catalog.json)开始，按实验 ID 获取数据文件、关联合并键、对照组与解释边界。每页先给出比较问题、图表与结论，再链接逐种子评估和实际运行版本。指标、字段和后续整理方式见[数据说明](DATA.md)。

[全局运行索引](run_index.csv)与[分析索引](analysis_index.csv)还收录可访问的历史运行证据、失败尝试及未归档运行，不等于新增公开结论。按环境、任务、方法和种子查询及生成覆盖矩阵见[环境与任务索引](../environments/README.md)；无法确认的记录见[索引审计](index_audit.json)。这些视图由 `scripts/experiment_index.py` 自动生成，原实验报告、CSV 和 scheduler 保持各自原有职责。

## 方法与基线对照

| 实验 | 设置 | 从哪里读起 |
| --- | --- | --- |
| [TS5-0.5M · Gap 因果对照与快速适应（Phase 1）](comparisons/ts5-0p5m-gap-causal-phase1/README.md) | 单前馈 VDN64，共享新 A 前缀，种子 2222/3535，M1(gap≥0.5) vs gap≥0 / Random-Matched / Small-Gap + B1 适应 | 已见 ACC、六未见任务分级 Zero-shot、B1 纯微调学习 AUC 与偏好梯度诊断。 |
| [LOUO-NoC · 零重叠兵种泛化（Phase 2）](comparisons/louo-noc-0p5m-generalization-phase2/README.md) | 5S→5Z→2S3Z→5C，种子 2222/3535，前 1.5M 步零 Colossus 暴露，六方法对比 | 零暴露期含 Colossus 任务 Zero-shot、5C 的 B1/B2 适应对比与旧任务保持。 |
| [TS5-0.5M · 原始 IGAPR-Top-1](comparisons/ts5-0p5m-igapr-top1/README.md) | 单前馈 VDN64，种子 2222/3535，原始共享 A 前缀，min-gap=margin=0.5 | 逐种子、逐任务及阶段评估、当前任务学习曲线、独立终评和逐局原始记录。 |
| [TS5-0.5M · IGAPR-PI](comparisons/ts5-0p5m-igapr-pi/README.md) | VDN64，种子 2222、3535 | 固定局面的最近胜局记忆、过程评估及独立终评。 |
| [TS5-1M · IGAPR 全合格对、单对与 GAC-VDN](comparisons/ts5-igapr-single-pair-gac/README.md) | 单前馈 VDN64，种子 2222/3535，A–E 各 1M | 六条运行的生效配置、逐种子配对、阶段胜率、学习 AUC 和独立终点评价。 |
| [TS5-1M · IGAPR 动作语义分组](comparisons/ts5-igapr-afg/README.md) | 同种子共享 A，四种动作对选择规则 | 逐阶段胜率、学习 AUC、遗忘及动作对类型。 |
| [TS5-1M · ASPR Power-2 与 IGAPR Top-1 截断 Softplus](comparisons/ts5-aspr-top1-truncated-gap1/README.md) | 截断点 0.5、参考 min-gap 1.0，seed 2222/3535 | 四条新分支的直接配对、各自旧对照及参考 Q 更新。 |
| [TS5-1M · TKPR-CPR共同前缀对照](comparisons/ts5-tkpr-cpr-1m/README.md) | 单前馈VDN64，seed3535/2222，A共用1M、B–E各1M | ER、K1、CPR、Refresh的保持矩阵、学习AUC、参考更新及梯度诊断。 |
| [TS5 · TKPR-Refresh 四方法对照](comparisons/ts5-tkpr-refresh/README.md) | 单前馈层 VDN64，seed 3535，五阶段各 2M | TKPR-K1、TKPR-Refresh、VDN-FT/ER 的评价矩阵、学习曲线数据、实际配置与记忆更新记录。 |
| [MEAL-SMAX · VDN-IGAPR 首轮对比](comparisons/meal-igapr-smax/README.md) | 3v3 两任务，种子 2222，CPU 与 GPU 各跑四种方法 | FT、A-GEM、Online EWC、IGAPR 的阶段评估、训练曲线及可复现补丁。 |
| [SZC · 双层 VDN64 约束方法结果](comparisons/szc-vdn64/README.md) | 追猎者 → 狂热者 → 巨像，33 条独立运行，每阶段 2M 步 | 集中查看 FRPR-Raw、RawLoss、Unfiltered、ReLU、TKPR、T1PR、ASPR-Max、CHI 与 VDN-FT/ER 的逐种子指标、同种子差值和诊断 CSV。 |
| [SZC · TKPR-K1 共同前缀对照](comparisons/szc-vdn64-tkpr-k1-shared/README.md) | 双层 VDN64，seed 2222、3535，各 1 个 S 前缀与 5 个 Z→C 分支 | 学习曲线、ACC/BWT/FWT/AUC、同前缀差值、偏好诊断和 Z/C 配对更新时间。 |
| [SZC-1M · RMSprop 共享前缀](comparisons/szc-vdn64-rmsprop-1m/README.md) | 双层 VDN64，seed 3535，每阶段 1M 步 | TKPR-K1、TKPR-K1-W、FRPR 的贪心学习曲线、阶段端点和同前缀配对差。 |
| [SZC · ASPR-3G-Adjacent vs TKPR-K1](comparisons/szc-vdn64-aspr-3g-adjacent/README.md) | 双层 VDN64，seed 2222、3535，共享 2M S，RMSprop，min_gap=0 | 逐阶段胜率、ACC/BWT/FWT/AUC、配对差、采样动作对与 G1-G3 离线违反率。 |
| [SZC · ASPR-3G min_gap 2×2](comparisons/szc-vdn64-aspr-3g-gap-ablation/README.md) | 3G/Adjacent × gap0/0.5，seed 2222、3535，共同 S | 配对 ACC/BWT/FWT/AUC、三类对违反率、实际约束量与 Q-gap 分布。 |
| [SZC · ASPR-3G / ASPR-4G](comparisons/szc-vdn64-aspr-groups/README.md) | 双层 VDN64，seed 2222、3535，共享 S，RMSprop，每阶段 2M 步 | 贪心曲线、ACC/BWT/FWT/AUC、分组完整分布及实际采样 CSV。 |
| [SZC · ASPR 与 Adam 优化器对照](comparisons/szc-vdn64-aspr-adam/README.md) | 双层 VDN64，seed 2222、3535，每阶段 2M 步 | 新版 ASPR、Adam TKPR-K1/K1-W/FRPR、RMSprop 与 VDN-FT 的训练及贪心曲线、端点和配对差。 |

## 回访与阶段干预消融

| 实验 | 设置 | 从哪里读起 |
| --- | --- | --- |
| [TS1-ALT-1M · IGAPR 更新与固定参考 Q](return-ablations/ts1-alt-igapr-reference-q/README.md) | S/Z 往返三轮，种子 2222/3535，同种子共享首段 S，Top-1 截断 Softplus | 逐阶段胜率、学习 AUC、配对差值、参考更新及独立终评。 |
| [TS4 · 回访时继续或取消偏好约束](return-ablations/ts4-vdn64-ranking/README.md) | 追猎者 → 狂热者 → 巨像 → 追猎者，种子 3535 | 先看 A₂ 回训曲线及配对差值，再看各任务终点。独立 VDN-FT 单列。 |

## 超参数与组件消融

| 实验 | 设置 | 从哪里读起 |
| --- | --- | --- |
| [TS5-1M · 参考 Q 更新 × 截断 Softplus](parameter-ablations/ts5-igapr-reference-q-truncation/README.md) | 固定／更新参考 Q × 普通／截断 Softplus，同种子共享 A 前缀 | 四组逐阶段指标、因子差值与终点评价。 |
| [TS5-1M · IGAPR Adaptive Gap Retention](parameter-ablations/ts5-igapr-adaptive-gap-retention/README.md) | 比例保持 0.5，有／无 0.5 上限，同种子共享 A 前缀 | 逐种子配对、学习曲线、偏好诊断和参考更新记录。 |
| [TS5-1M · IGAPR 固定截断点消融](parameter-ablations/ts5-igapr-fixed-margin-sweep/README.md) | 固定 0/0.25/0.375/0.5，同种子同逐阶段历史 | [系列分析入口](ts5-truncation-analysis.md)、逐阶段配对、激活比例、排序违反率和 Top-1 Flip。 |
| [TS5-1M · IGAPR 精确历史差异截断](parameter-ablations/ts5-igapr-exact-reference-gap/README.md) | Top-1 两组，精确参考差，种子 2222/3535 | [四种截断规则的分析入口](ts5-truncation-analysis.md)、配对差和同批激活诊断。 |
| [TS5-1M · IGAPR 动态截断](parameter-ablations/ts5-igapr-dynamic-margin/README.md) | Top-1 两组，固定 0.5、统一目标、逐对动态，种子 2222/3535 | E 末旧任务胜率、D/E 学习 AUC、逐对激活与独立终点评价。 |
| [TS5-1M · 原生 TKPR-K1 Gap 消融](parameter-ablations/ts5-native-tkpr-k1-gap/README.md) | 原生 topk_preference(k=1)，gap0/0.5 × 2222/3535 | 完整共同历史池、无状态筛选、实际动作对计数与配对性能。 |
| [TS5-1M · K1 与 gap0/0.5 扩展](parameter-ablations/ts5-vdn64-tc-gap-extension/README.md) | Seed2222/3535；10 新分支、6 旧 TC 分支复用 | 两个同种子四方法对照组、筛后共同状态、固定配额和 Q-gap。 |
| [TS5-1M · 传递闭包覆盖率](parameter-ablations/ts5-vdn64-tc-coverage/README.md) | 单层 VDN64，三个种子，3 个新 FT 参考与 9 个同 S 分支 | 相同 K1、预算、距离配额下的 Micro/Macro TC、ACC/BWT/FWT/AUC、Q-gap 与机制诊断。 |
| [SZC · TKPR K 值消融](parameter-ablations/szc-vdn64-tkpr-k/README.md) | 双层 VDN64，seed 1111，K=1、2、3、5 与 FRPR | 阶段末胜率、当前任务曲线、有效 K 分布及梯度诊断。 |
| [SZC · TKPR 排名位置消融](parameter-ablations/szc-vdn64-tkpr-rank-position/README.md) | 双层 VDN64，seed 2222、3535，R2/R3 四条完成，本批 K1 两条失败 | 同前缀逐种子结果、旧 K1 历史对照、锚点排名与失败记录。 |
| [SZC-1M · 动作对结构与 Top-1 比例](parameter-ablations/szc-vdn64-pair-structure-ratio/README.md) | 双层 VDN64，seed 3535，共用 S/Z 历史池，7 个结构组与 6 个比例组 | 逐任务胜率、等预算对照、实际比例、传递闭包和偏好梯度诊断。 |
| [SZC-1M · 动作对结构恢复间隔筛选](parameter-ablations/szc-vdn64-pair-structure-gap05/README.md) | 双层 VDN64，seed 3535，`min_gap=0.5`，7 个结构分支 | 实际筛选与共同状态覆盖、闭包、阶段表现及与旧批次的描述性差值。 |
| [SZC-1M · Top-1 加额外动作对距离](parameter-ablations/szc-vdn64-pair-distance/README.md) | 双层 VDN64，seed 2222、3535，7 个结构分支 | 同预算 Near/Mid/Far/随机/MaxGap 的 ACC–BWT Pareto、Q-gap、闭包和梯度。 |
| [SZC-1M · Far/Mid 额外对 Q-gap 筛选](parameter-ablations/szc-vdn64-pair-far-mid-gap/README.md) | 双层 VDN64，seed 2222、3535，2 个筛选分支 | 只筛额外对的共同状态配对、性能与优化诊断。 |
| [SZC-1M · K1 与 Q-gap 匹配非 Top-1](parameter-ablations/szc-vdn64-pair-gap-matched/README.md) | 双层 VDN64，seed 3535，复用旧 K1、Ratio-0 和共同参考线 | 最优可行 gap 匹配、残余误差、三组性能及离线 Top-1 保持诊断。 |

## 机制诊断

用于收录冻结模型屏蔽、筛选稳定性、任务历史以及网络相似性等分析。当前暂无公开结果。

## 策略行为分析

| 实验 | 设置 | 分析内容 |
| --- | --- | --- |
| [TS5-0.5M · 七方法分级未见任务 Zero-shot 摸底（Phase 0）](behavioral-analysis/ts5-0p5m-unseen-zeroshot-phase0/README.md) | 复用七方法阶段末全部检查点及 Init，6 个未见逻辑任务（L1/L2/L3，各 128 局） | E 末分级 Zero-shot、A→E 阶段轨迹、ACC vs Zero-shot 权衡与逐任务明细。 |
| [TS5 · Gap 与跨任务动作偏好一致性](behavioral-analysis/ts5-cross-task-gap-generalization/README.md) | 五任务、两训练种子、固定目标轨迹 | 20 个有向任务对的 Gap 分箱、单位重叠与成对区间。 |
| [TS5 · 源任务状态下的 Gap 一致性](behavioral-analysis/ts5-cross-task-gap-source-state/README.md) | 同一组权重与固定轨迹 | 源／目标任务状态并列，核对无共同单位类型的任务对。 |
| [TS5-1M · 三方法历史 Top-1 翻转率](behavioral-analysis/ts5-historical-top1-flip/README.md) | 两个种子、30 个阶段检查点，共享 A–D 固定历史 | 逐种子 Agent 与 Joint 翻转率、阶段矩阵和轨迹一致性核验。 |
| [SZC · VDN64 贪婪动作一致率](behavioral-analysis/szc-vdn64-greedy-action-agreement/README.md) | 冻结检查点与固定旧策略轨迹 | K1/K2/K3/K5/FRPR 的阶段间动作一致率、置信度和旧任务胜率。 |
| [SZC · VDN64 旧策略估计的动作价值损失](behavioral-analysis/szc-vdn64-action-regret/README.md) | 复用 AGR 的 1,408 局归档轨迹 | 比较动作变化的归一化损失、置信度和 VDN 团队损失。 |
| [SZC · VDN64 高损失动作的环境干预](behavioral-analysis/szc-vdn64-action-intervention/README.md) | 冻结 VDN64，新策略、高损失纠正、全纠正、旧策略各 128 局 | 比较实测胜率、回报和干预量。 |
| [SZC · 单智能体反事实动作干预](behavioral-analysis/szc-vdn64-counterfactual-action/README.md) | 同一 S 胜局三个决策点，冻结旧策略 | 检查 GRU 恢复，比较各合法动作的旧 Q 与干预后胜负。 |
| [SZC · Shapley-FRPR 独立验证](behavioral-analysis/szc-vdn64-shapley-frpr-validation/README.md) | 2222/3535，2 个旧任务与 3 个冻结端点 | 精确与排列近似对照，在留出胜局上配对比较 Shapley、随机及全量关系。 |
| [SZC · Shapley-FRPR](behavioral-analysis/szc-vdn64-shapley-frpr/README.md) | 双层 VDN64，seed 2222 和 3535，六个行为 Pilot | 真实动作分支、精确联盟枚举、回报与胜率 Shapley、同预算随机对照。 |

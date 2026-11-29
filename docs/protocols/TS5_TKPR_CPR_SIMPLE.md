# TS5-1M · TKPR-CPR-Simple

2026-11-29授权实现并运行。独立方法 `tkpr_cpr_simple`，以修正后的自身策略采集 `tkpr_k1_per_task8` 为基准：VDN单FF64，TS5 A→B→C→D→E，每阶段1M，种子2222/3535，RMSprop、FT replay、逐任务epsilon、min_gap0.5、weight1、temperature1、q_scale_floor0.1、每历史任务8条、有效任务等权归约，gradient_monitor_interval100，25k/32局周期评价与128局阶段末评价均一致。配置只改ID与方法块名称。

## 参考更新

任务首次训练结束，用该阶段策略采集最多100条成功轨迹与对应rollout Q；A直接复用同种子共同A前缀自身采集的池。之后该分支的轨迹池永久固定，不重采、不替换轨迹。初始化每池 `best_win_rate` 为采集策略的阶段末胜率，更新计数0；保存独立 `original_q_values` 以便追溯。

后续阶段结束，复用原已见任务评价row，不新增评价。每历史任务独立判断 `current_win_rate > best_win_rate`。严格提高才使用当前在线MAC（不是target）在torch.no_grad下按完整Episode从零隐状态RNN展开，分块8条，覆盖全部真实时间步（含末尾bootstrap）的全部动作Q，排除拼批padding。整池替换 `data.old_q_values`，随后推进best与累计Q更新次数；相等/下降原样保留。允许动作排序和Top-1改变，不使用置信度、状态筛选、uncertain mask、switch margin、Anchor、EMA或其他损失。原MAC隐状态和参数不变，不执行optimizer.step。

`reference_checkpoint`与逐轨迹`reference_phase`仍描述原始轨迹采集来源；`reference_q_checkpoint`/`reference_q_phase`单独描述目前整池Q的来源。不会误将两者混同。`original_q_values`保持原始采集Q，训练只读实际old_q_values。此方法不叠加原CPR有效掩码；K1损失函数与采样归约完全复用。

## 实验与记录

只新增两个B–E分支，名义新增8M步，复用与现有PerTask8相同的A模型/target/optimizer/counters/RNG与A成功池。不重训对照，不读取FT参考的B/C/D未来池。固定指同一分支采集后不再改轨迹，不假定不同方法后期策略采集的轨迹完全相同。历史PerTask8结果只读，两个种子不支持稳健显著性推断。

配置：`configs/continual/action_preference/ts5/own_policy/tkpr_cpr_simple_seed2222.json`、`tkpr_cpr_simple_seed3535.json`。执行工作区 `/home/wyh/marl_method_lab_cpr_simple`，独立分支 `experiment/tkpr-cpr-simple`。准备完整计划：`scripts/prepare_cpr_simple.py`。计划主仓库 `results/ts5_tkpr_cpr_simple_20261129/plan.json` 包含2训练+2最终独立进程128局复核+1终态报告与提交；全局/队列上限6。

`tkpr_cpr_simple_q_updates.jsonl`逐阶段/历史任务记录当前胜率、更新前best、更新后best、门控、累计Q更新次数、重评轨迹数、更新Q向量数、Top-1变化数/比例、Q来源phase/checkpoint和耗时。Top-1变化率分母为合法动作至少2个的真实决策（非bootstrap、padding、终止后），这是诊断分母而非Q更新筛选；门控未过时变化率缺失，不填0。完整Q替换包括bootstrap。新任务首次初始化不计作历史Q更新。

终态报告输出 `docs/results/parameter-ablations/ts5-tkpr-cpr-simple/`，包含ACC/BWT/FWT、逐任务胜率和Learning AUC、配对差、实际采样、梯度、参考Q更新及来源清单。AUC沿用PerTask8的phase_start/periodic/stage_end梯形积分并除以实际阶段步数，保留原regular/focus端点定义；最终独立进程评价复用focus种子，不称独立测试集。E末Q更新不影响已完成的E训练。

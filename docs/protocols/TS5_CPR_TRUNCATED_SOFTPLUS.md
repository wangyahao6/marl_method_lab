# TS5-1M CPR-Simple 截断 Softplus 配对实验

复用 [动态参考普通 Softplus 和 Hinge-0.5](https://github.com/wangyahao6/marl_method_lab/blob/33ff28f17ae81c866e314bc4446868dd8b05b7f3/docs/results/parameter-ablations/ts5-cpr-simple-hinge/README.md) 的两个同种子对照。截断版的达标前梯度与普通 Softplus 相同，达到同 Hinge 的目标间隔后归零。比较截断版与普通 Softplus 检验移除达标后的梯度，比较截断版与 Hinge-0.5 检验达标前的梯度曲线。

两条新增分支从 `ts5_tc_coverage_20261123_reference_seed{2222,3535}` 的归档 A 前缀和 A 成功池继续，B–E 各 1M，名义新增 8M 环境步。沿用单前馈层 VDN64、RMSprop、FT TD 回放、逐任务探索、K1、参考 `min_gap=0.5`、参考尺度下限 0.1、偏好权重与温度均为 1。截断目标 `margin=0.5`。各分支后续任务由自身阶段末策略首次建池，固定成功轨迹，严格胜率门控才整池更新参考 Q。每个历史任务每次抽 8 条轨迹，每池最多 100 条。归约沿用两组版，达标零梯度对仍在平均分母中。

使用 `configs/continual/action_preference/ts5/cpr_simple_truncated_softplus/m05_archived_prefix.json` 和显式归档 `--parent`。远端 `scripts/prepare_cpr_truncated_softplus.py` 生成 `results/ts5_cpr_truncated_softplus_20261202/plan.json`，包括两训练、两个最终 128 局独立进程复核、离线机制诊断和汇总。原评价配置保留阶段开始与周期 32 局、阶段末每任务 128 局的原评价种子块。

主结果按训练种子比较 D/E 学习 AUC、E 末 A–D 平均胜率，补充逐任务胜率、ACC、BWT 和 FWT。学习 AUC 按阶段开始、周期和阶段末胜率对实际环境步归一化积分。在线日志沿用偏好／TD 梯度比，记录达标与顺序违例。离线在相同模型、历史轨迹与参考 Q 上计算三种偏好梯度，注明参考快照来源。两个种子作配对描述。

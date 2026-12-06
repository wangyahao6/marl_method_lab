# TS5-1M IGAPR（Top-1 两组）

使用 `tkpr_cpr_simple_truncated_softplus` 选择 [IGAPR 截断 Softplus 代表实现](../VDN_ACTION_SET_PREFERENCE.md#igapr-的参考-q-更新与截断-softplus)。协议采用单前馈 VDN64、FT TD 回放、逐任务探索、每历史任务每次采样 8 条完整轨迹、有效决策等权。参考筛选阈值 `min_gap=0.5` 和当前间隔截断点 `margin=0.5` 是已验证的代表值。

```sh
.venv/bin/python scripts/run.py --suite vdn_action_set --algorithm vdn_1ff \
  --method tkpr_cpr_simple_truncated_softplus --seed 2222 --run-id ts5_igapr_truncated_2222 \
  --protocol configs/continual/action_preference/ts5/cpr_simple_truncated_softplus/m05_shared_prefix.json \
  --preference-role shared-branch --dry-run
```

[共享前缀配置](../../configs/continual/action_preference/ts5/cpr_simple_truncated_softplus/m05_shared_prefix.json)使用前缀注册表按种子解析或建立 A 的训练状态及历史池。从 B 起各分支使用自身策略采集后续轨迹，并按严格胜率门控重评旧任务参考 Q。

复现已完成的两种子配对时，使用[归档配置](../../configs/continual/action_preference/ts5/cpr_simple_truncated_softplus/m05_archived_prefix.json)，并通过 `--parent` 显式指定同种子的归档 A 前缀 `ts5_tc_coverage_20261123_reference_seed{2222,3535}`。原训练版本为 `a7e9c704dfb8d76b85b9a79f69753cfb33d96d51`。原对照的训练、逐次评价与配对汇总归属各自实验记录。

## 最强合格对手单对对照

[单对配置](../../configs/continual/action_preference/ts5/cpr_simple_truncated_softplus/m05_single_pair_archived_prefix.json)设置 `pair_reduction: max`。每个有效历史决策先照常筛选跨组对，再取当前在线 Q 最高的合格对手，与参考 Top-1 计算原截断 Softplus。对手并列时取动作索引最小者。动作对计数和间隔诊断均基于选中的对，旧配置默认仍对全部合格对求均值。两个分支分别复用固定截断 0.5 基线同种子的 A 前缀及历史池。

## GAC 对照

[GAC 配置](../../configs/continual/action_preference/ts5/gac.json)通过 `--method gac` 运行 TS5‑1M。每个候选记录对应回放中的一个有效智能体决策。按延迟蓄水池分配槽位，只对最终被分配的候选重放在线网和目标网。保存双方一致的合法贪心动作和两个原始 Top‑1/Top‑2 间隔的较小值。固定记录直到被替换，未通过对齐时保留原槽。对辅助池均匀抽 64 条，用原始 Q 的 `relu(0.5 * historical_gap - current_gap)` 与 TD 损失联合更新，后者仍使用 FT。在线最强对手从全部其他合法动作选取。每个阶段切换前从该阶段的 TD 池构建或更新辅助池，GRU 从回合开始展开。已有 A 前缀必须包含 TD replay 快照。

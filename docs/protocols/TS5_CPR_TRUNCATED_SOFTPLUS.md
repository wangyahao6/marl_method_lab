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

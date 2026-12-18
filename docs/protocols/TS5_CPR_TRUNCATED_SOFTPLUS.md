# TS5-1M IGAPR（Top-1 两组）

使用 `tkpr_cpr_simple_truncated_softplus` 选择 [IGAPR 截断 Softplus 代表实现](../VDN_ACTION_SET_PREFERENCE.md#igapr-的参考-q-更新与截断-softplus)。协议采用单前馈 VDN64、FT TD 回放、逐任务探索、每历史任务每次采样 8 条完整轨迹、有效决策等权。参考筛选阈值 `min_gap=0.5` 和当前间隔截断点 `margin=0.5` 是已验证的代表值。

```sh
.venv/bin/python scripts/run.py --suite vdn_action_set --algorithm vdn_1ff \
  --method tkpr_cpr_simple_truncated_softplus --seed 2222 --run-id ts5_igapr_validation_2222 \
  --protocol configs/continual/action_preference/ts5/cpr_simple_truncated_softplus/m05_validation_shared_prefix.json \
  --preference-role shared-branch --dry-run
```

[共享前缀配置](../../configs/continual/action_preference/ts5/cpr_simple_truncated_softplus/m05_validation_shared_prefix.json)使用前缀注册表按种子解析或建立 A 的训练状态及历史池。从 B 起各分支使用自身策略采集后续轨迹。每任务独立使用 128 局验证（四个种子各 32 局），阶段末验证胜率达到或超过历史最佳时在原有轨迹上重算参考 Q。回访沿用原池。`reference_validation.comparison` 取 `ge` 时允许平局刷新，取 `gt` 时要求严格提升。两种模式均使用独立验证。`reference_validation.jsonl` 记录验证种子、来源检查点、逐局结果及独立验证交互步数。复用 A 前缀时，从 A 末检查点补算新验证块基线。正式评估继续用于结果汇报。

在下述原训练版本中复现已完成的两种子配对时，使用[归档配置](../../configs/continual/action_preference/ts5/cpr_simple_truncated_softplus/m05_archived_prefix.json)，并通过 `--parent` 显式指定同种子的归档 A 前缀 `ts5_tc_coverage_20261123_reference_seed{2222,3535}`。历史运行使用正式阶段末胜率和严格提升门控。原训练版本为 `a7e9c704dfb8d76b85b9a79f69753cfb33d96d51`。原对照的训练、逐次评价与配对汇总归属各自实验记录。

## TS5-0.5M Good-1
In ts5/good1.json, good_gap overrides k for loss and diagnostics. Legal actions within
1.0 normalized reference units of the maximum (inclusive) form the upper group.
Only cross-group pairs with normalized reference gap >= 1.0 contribute equally
within a decision. The effective k histogram records upper group size. The legacy
ASPR Power-2 CPR branch used a strict upper-group cutoff. This branch uses
truncated Softplus at 0.5 and independent validation with ties accepted.

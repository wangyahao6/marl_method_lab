# TS5-1M CPR-Simple + Margin Hinge

首选配置 `configs/continual/action_preference/ts5/cpr_simple_hinge/m05_shared_prefix.json` 使用单前馈 VDN64、FT TD 回放、逐任务探索、K1、`min_gap=0.5`、`margin=0.5`、偏好权重和温度均为 1。种子由命令选择。

```sh
.venv/bin/python scripts/run.py --suite vdn_action_set --algorithm vdn_1ff \
  --method tkpr_cpr_simple_hinge --seed 2222 --run-id ts5_cpr_hinge_m05_2222 \
  --protocol configs/continual/action_preference/ts5/cpr_simple_hinge/m05_shared_prefix.json \
  --preference-role shared-branch --dry-run
```

共享前缀注册表负责解析对应种子的 A 前缀。分支初始化时复制 A 成功池，用 A 阶段末任务胜率初始化门控，并保留初始 Q。后续任务由各自分支首次训练结束时采集。阶段末严格胜率门控、全量参考 Q 重评估与 Hinge 损失见[方法说明](../VDN_ACTION_SET_PREFERENCE.md#cpr-simple-与-margin-hinge)。

六个归档 Hinge JSON（Margin 0.25、0.5、1.0 × 2222、3535）以及 `own_policy/` 下两个 CPR-Simple Softplus JSON 用于复现已完成实验。它们通过 `own_policy_history: true` 指定历史恢复口径，启动时配合 `--preference-role shared-branch --parent <同种子的归档 pair-reference 运行>` 使用。归档前缀只提供 A 状态和 A 成功池，后续池由分支生成。保存的原实验启动版本和逐种子证据见[配对报告](https://github.com/wangyahao6/marl_method_lab/blob/33ff28f17ae81c866e314bc4446868dd8b05b7f3/docs/results/parameter-ablations/ts5-cpr-simple-hinge/README.md)。

合入 `main` 后使用显式方法名选择此实现。省略 `--method` 时仍按通用启动默认值使用原生 TKPR-K1。

# PEAR 组合配置

在仓库根目录预览。去掉 `--dry-run` 会实际提交运行。

```sh
python scripts/run.py --suite smacv2 --preference-role shared-branch --protocol configs/continual/components/ts5_top1.json --seed 2222 --run-id preview_ts5 --dry-run
python scripts/run.py --suite smac --protocol configs/continual/components/marines_pia_top1.json --seed 2222 --run-id preview_marines --dry-run
```

[TS5](ts5_top1.json) 与 [Marines](marines_pia_top1.json) 引用同一个 [Top-1 方法](method/top1.json)。各片段路径相对于实验文件，重复顶层字段或冲突的命令行算法、方法会报错。原有扁平配置仍可直接读取。启动计划记录片段路径，运行目录的 `protocol.json` 保存合并后的协议，`resolved_config.json` 同时记录协议与实际网络、训练参数。

| 选择 | 作用 |
| --- | --- |
| sequence | 任务、阶段预算、环境和采集设置 |
| backbone | 引用原有算法 YAML，原版 SMAC 可选 PIA 搭配 VDN 或 PopulationQMixer |
| method | 选择动作对、损失和记忆策略 |
| evaluation | 训练中复测已见任务、参考验证和独立终评 |

## 方法

两套驱动共用[协议参数](../../../drivers/continual/common/pear.py)、[动作对与截断损失](../../../src/learners/pear.py)和[参考更新](../../../drivers/continual/memory/cpr_simple.py)。保留原有方法标识 `tkpr_cpr_simple_truncated_softplus`。环境各自负责采样及重建历史批次。

- [Top-1](method/top1.json) 使用历史最优合法动作。
- [Set-Top2](method/set_top2.json) 从参考差距小于 0.25 的前两名中按当前 Q 选代表，负集相对历史最优差距至少为 0.5。可用 `positive_selector=hysteresis`。
- [good-1](method/good1.json) 按归一化差距 ≤ 1 和 > 1 分组，保留间隔 ≥ 1 的跨组对。
- [PI](ts5_pi.json) 仅用于 SMACv2，固定初局并更新成功轨迹，独立建池，不使用共享前缀或验证刷新。
- [Value Cloning](method/value_cloning.json)（`value_cloning`）与 PEAR 共用同一 `td_top_return` 历史记忆池（阶段末从 TD 缓冲区最近 `td_return_window=1000` 条轨迹中按累计回报降序取前 `100` 条，零额外采集步数；历史复现可显式设 `episode_selection="win_only"`）与静态参考 Q，对所有合法动作施加 MSE 价值克隆损失，不做参考验证刷新；支持 [TS5](ts5_value_cloning.json)、[Marines](marines_pia_value_cloning.json) 和 [SZ](sz_pia_value_cloning.json)。

TS5 共享分支需要已有前缀。原版 SMAC 支持 prefix_only 和 fork_from。修改组合参数后应核对前缀哈希。运行时保存 resolved_config.json。

## 评估与历史复现

- 新示例使用 reference_validation.version=2，gt 严格提升才刷新，ge 允许平局。验证写入 reference_validation.jsonl。
- SMACv2 扁平 CPR 配置沿用 7228c43 的 v1 规则，缺省使用 97101 和 97102 各 32 局，严格提升才刷新。复现 a19ffcb 缺省按阶段末胜率判断的实验请使用原提交。
- 原版 SMAC 的 pear_validation 按 v1 允许平局，无验证块时按阶段末胜率严格提升。保留原 final_seeds。
- final_evaluation 指定独立终评种子和每种子局数。终评单独调用，显式 --episodes 覆盖每任务总局数。

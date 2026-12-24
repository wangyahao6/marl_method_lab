# 原版 SMAC 变人数序列

| 名称 | 配置 | 训练顺序 |
| --- | --- | --- |
| SMAC-Marines | marines.json | 5m_vs_6m → 13m → 4m → 8m_vs_9m |
| SMAC-SZ | sz.json | 2s1z_vs_3z → 2s3z → 3s5z → 2s2z_vs_4s |

每阶段 500,000 环境步，单条路径 2M。默认逐任务重置探索与 TD 回放，每 25k 步和阶段末评估全部已见任务，每任务 32 局。按阶段记录 ACC、BWT、FWT。

驱动直接调用原版 `smac.env.StarCraft2Env`。原生地图使用 SMAC 注册值。13m、4m、2s1z_vs_3z、2s2z_vs_4s 复用仓库地图文件，缺少注册时在进程内补充元数据，回合上限分别为 150、70、100、100。保留真实智能体数，默认按序列最大规模补齐输入和动作维度，屏蔽不存在的目标。地图文件来源见[来源记录](PROVENANCE.md)。

在安装了原版 SMAC、PySC2 及 runtime/StarCraftII 的环境中，首次使用先准备独立地图目录，再预览协议。将 marines 换为 sz 可选另一条序列。

```sh
python scripts/install_smac_sequence_maps.py --apply
python scripts/run.py --suite smac --task marines --seed 2222 --run-id smac_marines_preview --dry-run
```

默认使用单前馈层 VDN64 和 TKPR-K1。FT 基线指定 `--method baseline`。旧驱动结果不可作为本版结果。

## Population-Invariant Attention

```sh
python scripts/run.py --suite smac --task sz --architecture pia --algorithm qmix_population --method tkpr_cpr_simple_truncated_softplus --seed 2222 --run-id sz_pia_qmix_igapr_preview --dry-run
```

- `--architecture padding` 是默认对照，旧协议缺省时沿用原网络。选择 `pia` 后使用实体注意力 Agent，`vdn` 提供 VDN64 训练配置，原固定输入前馈层由实体编码器替代。架构只作用于 Marines / SZ。切换架构要分别初始化模型与历史池。终评读取本次运行保存的 protocol.json。
- 参考 [MACPro](https://github.com/lilh76/MACPro/blob/950b7a259eb5fe171dcc8f3e24f5fd1448b92466/src/modules/agents/attn_agent.py) 的自身查询与分组聚合，以及 [COMAD](https://github.com/yuchen2003/comad-icml26/blob/206556b0245416aaa96d8bb2a986ece0958e5efd/src/modules/agents/transfer/tr_agent.py) 的逐目标动作头。当前实现只使用局部观测做决策。每行 9 维，顺序为自身、队友、敌人。自身前四维为移动可行性，其他实体为可见或可攻击标记、距离和相对坐标。后五维为生命、护盾和 Marine / Stalker / Zealot。敌我类型位统一。不可见及死亡行不参与聚合。
- 自身与上一步动作类别产生查询，分别聚合队友与敌人，再送入 GRU。敌人行附带上一步目标标记。共享攻击头按环境索引产生每名敌人的分数，共 6 + 敌人数个动作，沿用环境合法动作掩码。IGAPR 按历史 layout 重建人数和观测、动作宽度，保存和比较原始合法动作 Q，沿用原来的排序、刷新和损失。
- VDN 仍对真实人数求和。两种 Agent 的序列 QMIX 共用变人数 Mixer，按全局状态编码双方实体和上一步动作，由状态超网络生成非负混合权重，加上状态偏置和价值项。支持 FT、TKPR-K1 与 IGAPR。ER、EWC、MAS、A-GEM 的辅助 TD 实现依赖 VDN 求和，只用于 VDN。其他环境继续使用原 Mixer。

## PIA QMIX comparison
Use prefix_only to stop after the first FT stage and save fork.th, then fork_from
to restore networks, optimizer, counters, RNGs and (except FT) the initial pool.
The per-task TD buffer is cleared at switch. pear_validation supplies separate
validation seeds and enables ties. final_seeds are reserved for final evaluation.
Set uses positive_gap 0.25 with positive_selector max or hysteresis, without a cap.

## TS4

[TS4 协议](../configs/continual/task_transfer/ts4.json)使用 SMACv2。前三段分别为 5S、7Z、3C 镜像，D 为 7Z 对 6Z1S。每段 500k，累计 2M。B 和 D 的我方相同，历史池及评价按阶段分别记录。每 25k 步和阶段末复测全部已见任务。PEAR 独立验证和独立终评各使用每任务 128 局。默认 padding，可选 pia。历史 `--suite ts4` 为旧驱动别名。

```sh
.venv/bin/python scripts/run.py --suite smacv2 --task TS4 --architecture pia --algorithm qmix --method tkpr_cpr_simple_truncated_softplus --seed 2222 --run-id ts4_preview --dry-run
```

## TS5-VAR-0.5M

[协议](../configs/continual/task_transfer/ts5_var_0p5m.json)使用 SMACv2 的 ExactProtoss 和变人数驱动。双方镜像，依次为 5S → 7Z → 3C → 4S6Z → 2Z3C。沿用 TS5-0.5M 的累计阶段边界，每 500k 步切换一次，总计 2.5M。每 25k 步及阶段末复测全部已见任务，每任务 32 局。

```sh
.venv/bin/python scripts/run.py --suite smacv2 --task ts5-var-0.5m --architecture pia --seed 2222 --run-id ts5_var_preview --dry-run
```

默认 padding，最多 10 名队员、16 个动作槽位。PIA 按真实人数生成动作，保留自身位置和 S/Z/C 兵种位。两种架构均使用真实智能体行数。不要直接载入原 TS5 的固定宽度检查点。若比较人数变化的效果，对照组也应使用相同编码、网络和驱动。

## MACPro 全局状态 Mixer

可选 `--algorithm qmix_macpro_attn`。沿用当前 Agent 和训练驱动，仅替换 Mixer。原有 `qmix` 在此驱动仍解析为 `qmix_population`，局部观测多头注意力 `qmix_attn` 保持原义。

```sh
python scripts/run.py --suite smac --task marines --architecture pia --algorithm qmix_macpro_attn --method baseline --seed 2222 --run-id macpro_mixer_preview --dry-run
```

依据 [MACPro 950b7a25](https://github.com/lilh76/MACPro/tree/950b7a259eb5fe171dcc8f3e24f5fd1448b92466/src) 的 qmix_attn.yaml、q_learner_macpro_attn、sc2_decomposer 和 qmix_macpro_attn 移植，许可见 [Apache 2.0](../src/modules/mixers/MACPro-LICENSE)。使用无时间步字段的原生 state，友敌宽度分别为 Marines 4/3、SZ 7/6、生成式 Protoss 8/7。按真实人数和 state 宽度还原敌人数，上一动作保留前六维并求和攻击列。实体线性编码 64 维，Q/K 为 8 维，未缩放点积沿 dim=1 归一化，原始实体嵌入加权后取均值。全局向量逐友军复制，混合层宽 32，W1 和 W2 取绝对值，b1、W2、V 沿友军维平均。沿用序列驱动的 QMIX 方法兼容范围。

## MACPro PIN Agent

`--architecture pin` 选择 [MACPro AttnAgent](https://github.com/lilh76/MACPro/blob/950b7a259eb5fe171dcc8f3e24f5fd1448b92466/src/modules/agents/attn_agent.py) 的共享特征层和单个动作头。保留项目的学习器、历史回放和方法选择，不引入 MACPro 的任务探测或多头选择。原有 `pia` 仍使用 PopulationAttention。

PIN 直接读取移动、敌军、友军、自身顺序的原生观测。Marines、SZ、生成式 Protoss 的实体宽度分别为 5、8、9，自身含移动宽度为 5、8、11。按真实人数生成从 1 开始的四位二进制 ID，最多 15 人。敌军输入包含上一动作对应的攻击位。友敌分别做 8 维缩放点积注意力，保留零观测行，动作合法性由控制器处理。网络参数与 PIA 不兼容，应使用 PIN 自己的前缀。

```sh
python scripts/run.py --suite smacv2 --task TS4 --architecture pin --algorithm qmix_macpro_attn --method baseline --seed 2222 --run-id ts4_pin_preview --dry-run
```

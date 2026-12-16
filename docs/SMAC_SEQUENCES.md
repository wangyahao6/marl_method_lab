# 原版 SMAC 变人数序列

| 名称 | 配置 | 训练顺序 |
| --- | --- | --- |
| SMAC-Marines | marines.json | 5m_vs_6m → 13m → 4m → 8m_vs_9m |
| SMAC-SZ | sz.json | 2s1z_vs_3z → 2s3z → 3s5z → 2s2z_vs_4s |

每阶段 500,000 环境步，单条路径 2M。默认逐任务重置探索与 TD 回放，每 25k 步和阶段末评估全部已见任务，每任务 32 局。按阶段记录 ACC、BWT、FWT。

驱动直接调用原版 `smac.env.StarCraft2Env`。原生地图使用 SMAC 注册值。13m、4m、2s1z_vs_3z、2s2z_vs_4s 复用仓库地图文件，缺少注册时在进程内补充元数据，回合上限分别为 150、70、100、100。保留真实智能体数，按序列最大规模补齐输入和动作维度，屏蔽不存在的目标。地图文件来源见[来源记录](PROVENANCE.md)。

在安装了原版 SMAC、PySC2 及 runtime/StarCraftII 的环境中，首次使用先准备独立地图目录，再预览协议。将 marines.json 换为 sz.json 可选另一条序列。

```sh
python scripts/install_smac_sequence_maps.py --apply
python scripts/run.py --suite smac_sequence --protocol configs/continual/smac_sequence/marines.json --seed 2222 --run-id smac_marines_preview --dry-run
```

默认使用单前馈层 VDN64 和 TKPR-K1。FT 基线指定 `--method baseline`。旧驱动结果不可作为本版结果。

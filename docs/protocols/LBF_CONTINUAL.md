# LBF 五任务持续学习（标准协议）

## 任务与环境规则

采用 MACPro 风格的 5 动作自动采集 Level-Based Foraging（参考 [MACPro 环境与任务序列](https://github.com/lilh76/MACPro/blob/950b7a259eb5fe171dcc8f3e24f5fd1448b92466/src/config/tasks/lbf.yaml)）作为项目唯一标准 LBF 实现，注册名为 `lbf`（`src/envs/lbf.py`）：

- **地图与实体**：5×5 全图视野，2 名智能体在左上 2×2 区域不重复出生，等级均匀采样自 `{1, 2}`；1 个协作食物，食物等级等于两智能体等级之和。
- **动作与采集**：5 动作（`NOOP / NORTH / SOUTH / WEST / EAST`）始终全部开放，非法移动原地等待，移动同步结算；移动后两智能体同时与食物相邻即自动完成协作采集，团队回报为 `1.0`（个人按等级比例分配）。
- **限时与终态**：单局限时 25 步。与上游 MACPro Gymma 包装一致，超时失败不返回 `episode_limit`（仅记录 `timeout=True`），按终态 `terminated=1` 截断自举，仅阶段预算 `max_steps` 截断保留 bootstrap。
- **观测与状态**：每智能体观测 10 维（食物 3 + 自身 3 + 队友 3 + 个人得分 1），全局状态 10 维（食物 3 [采集后清零] + 两玩家 6 + 团队得分 1）。
- **任务序列**：`topright → right → bottomright → bottom → bottomleft`，每阶段 400k 步，单路径累计 2M 步（[标准 2M 协议](../../configs/continual/action_preference/lbf/lbf_2m.json)）。

## 启动与算法支持

LBF 五个任务的智能体数量、观测与动作维度固定不变，统一使用标准单前馈骨架 `--architecture padding`（64 维 `single_ff_rnn`），支持标准 VDN（`vdn`）、标准 QMIX（`qmix`，64 维混合隐层 `QMixer`）与 QMIX-Attn（`qmix_attn`）；支持 PEAR（`tkpr_cpr_simple_truncated_softplus`，默认）、Value Cloning（`value_cloning`）及基线 FT / ER。

```bash
# 标准 QMIX（PEAR / ER / FT）
python scripts/run.py --suite lbf --architecture padding --algorithm qmix --method tkpr_cpr_simple_truncated_softplus --seed 2222 --run-id lbf-qmix-pear-s2222
python scripts/run.py --suite lbf --architecture padding --algorithm qmix --method baseline --replay-on-switch er --seed 2222 --run-id lbf-qmix-er-s2222
python scripts/run.py --suite lbf --architecture padding --algorithm qmix --method baseline --replay-on-switch ft --seed 2222 --run-id lbf-qmix-ft-s2222

# Value Cloning（零额外 rollout 的 td_top_return 记忆）
python scripts/run.py --suite lbf --architecture padding --algorithm qmix --method value_cloning   --protocol configs/continual/action_preference/lbf/lbf_2m_value_cloning.json   --seed 2222 --run-id lbf-qmix-vc-s2222
```

上述方法均使用逐任务重新退火的 ε（`1.0 → 0.05` / 50k 步），切换阶段保留网络、目标网络与优化器。PEAR 默认采用 FT TD 经验池、`td_top_return` 零额外交互建库（尾部 1,000 局按回报取前 100 局，每旧任务采样 8 局）、Top-1 跨组截断 Softplus（`min_gap=0.5`、`margin=0.5`）及 128 局独立验证参考 Q 刷新（缺省 `comparison="ge"`）。

## 过程评测与独立终评

每 25,000 步及阶段末以固定种子块（`91101`/`91102`，每任务 32 局）贪心复测所有已见任务，并在首次进入新任务前与初始模型处采集 FWT 参照。训练完成后使用独立种子块（`98101–98104` × 32 局 = 128 局/任务）评估最终阶段 Agent 检查点：

```bash
python scripts/evaluate.py --run runs/lbf/lbf-qmix-pear-s2222 --episodes 128
```

产物写入 `runs/lbf/<run-id>/`，包含生效协议与源码快照、`evaluations.jsonl`、`continual_metrics.jsonl`、`retention.json`、阶段检查点与 `evaluation/<timestamp>/result.json`。

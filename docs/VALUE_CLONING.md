# Value Cloning（CLEAR 风格价值克隆基线）

将 CLEAR（Rolnick et al., NeurIPS 2019）中的价值克隆惩罚（类比 Policy Distillation 中的 Q-MSE 蒸馏，Rusu et al., ICLR 2016）适配到值分解持续多智能体强化学习（VDN / QMIX，含固定阵容与变人数 PIN 架构），作为与 PEAR 严格控制变量的**“绝对 Q 值锚定 vs. 相对动作偏好保持”**对照基线。

## 1. 损失与机制

- **历史记忆与采样口径**：与 PEAR 共用完全相同的 `PreferenceHistory` 默认构建方式 `td_top_return`（零额外环境交互：阶段末直接从当前任务 TD 回放缓冲区的最近 `td_return_window=1000` 条完整轨迹中，不分胜负按累计回报降序取前 `100` 条、同回报按最近优先，再用阶段末在线网络单次无梯度前向展开写入 `old_q_values`；历史复现可显式指定 `action_set.episode_selection="win_only"`），TD 回放为 `ft`，每步从每个非空历史任务独立采样 `batch_episodes_per_task`（默认 `8`）条完整轨迹，从零隐状态展开当前在线网络得到 $Q_\theta(h_t^i, a)$。
- **静态参考 Q**：保留轨迹收集时写入的参考 Q 值，**不执行** PEAR 的验证门控动态刷新；任务回访结束时按最新池覆盖该任务记忆。
- **合法动作掩码 MSE**：对每个存活有效决策步 $(b, t, i)$（满足 `decision_masks(batch)` 且至少有 1 个合法动作），仅在合法动作 $\mathcal{A}_{\text{legal}}(b, t, i)$ 上计算均方误差（通过 `torch.where` 隔离非法动作，避免填充/非有限值污染梯度）：

  $$\ell_{\text{VC}}(b, t, i) = \frac{1}{|\mathcal{A}_{\text{legal}}(b, t, i)|} \sum_{a \in \mathcal{A}_{\text{legal}}(b, t, i)} \big(Q_\theta(h_t^i, a) - Q_{\text{ref}}(h_t^i, a)\big)^2$$

  任务内对所有有效决策步求平均，跨历史任务等权求平均（与 PEAR 相同），乘以 `value_cloning.weight`（默认 `1.0`）后加到当前任务的 `td_loss` 上。
- **不包含策略蒸馏**：VDN / QMIX 无独立 Actor 头，锚定合法动作的 Q 向量本身即隐式锚定了贪心策略，且避免引入额外温度 $\tau$ 与双权重超参。

## 2. 实现位置与适配范围

| 路径 | 职责 |
| --- | --- |
| `drivers/continual/common/value_cloning.py` | 纯 Python 常量与协议参数校验（`METHOD = "value_cloning"`、`weight >= 0`） |
| `src/learners/value_cloning.py` | `value_cloning_loss`、`value_cloning_statistics` 与 `ValueCloningPreference` |
| `drivers/continual/action_set_protocol.py` / `action_set_train.py` | SMACv2 固定阵容（TS5 / TS1-ALT / SZC，支持 VDN/QMIX 与 `shared-branch` 复用 A 前缀） |
| `drivers/continual/smac_sequence_protocol.py` / `smac_sequence_train.py` | 原版 SMAC（Marines / SZ）与 SMACv2 变人数（TS5-VAR-0.5M），支持 padding 与 PIN + MACPro-Attn / VDN 及 `fork_from` |
| `drivers/continual/lbf_train.py` / `scripts/launchers/lbf.py` | LBF 五任务持续学习 |
| `drivers/continual/common/metrics.py` | 记录 `preference_loss`、`q_mse`、`q_rmse`、`q_mae`、`q_mean_signed_shift`、`legal_actions`、`top1_flip_rate` |

## 3. 配置与启动预览（`--dry-run`）

```sh
# 1) SMACv2 TS5-0.5M（模块化组合配置，复用与 PEAR 相同的共享 A 前缀）
python scripts/run.py --suite smacv2 --preference-role shared-branch \
  --protocol configs/continual/components/ts5_value_cloning.json \
  --seed 2222 --run-id preview_ts5_vc --dry-run

# 2) SMACv2 TS5-0.5M（扁平协议，可选任意 VDN/QMIX 骨干）
python scripts/run.py --suite smacv2 --algorithm vdn_1ff --method value_cloning \
  --protocol configs/continual/action_preference/ts5/vdn_value_cloning_0p5m.json \
  --preference-role shared-branch --seed 2222 --run-id preview_ts5_vc_flat --dry-run

# 3) 原版 SMAC Marines / SZ（PIN + MACPro-Attn 模块化配置或 --task 快捷入口）
python scripts/run.py --suite smac \
  --protocol configs/continual/components/marines_pin_min_value_cloning.json \
  --seed 2222 --run-id preview_marines_vc --dry-run

python scripts/run.py --suite smac --task sz --architecture pin --algorithm qmix_macpro_attn \
  --method value_cloning --seed 2222 --run-id preview_sz_vc --dry-run

# 4) SMACv2 TS5-VAR-0.5M（变人数 PIN + MACPro-Attn）
python scripts/run.py --suite smacv2 --task ts5-var-0.5m --architecture pin \
  --algorithm qmix_macpro_attn --method value_cloning --seed 2222 --run-id preview_ts5_var_vc --dry-run

# 5) LBF 2M
python scripts/run.py --suite lbf --method value_cloning \
  --protocol configs/continual/action_preference/lbf/lbf_2m_value_cloning.json \
  --seed 2222 --run-id preview_lbf_vc --dry-run
```

# MACPro Marines / SZ 持续学习协议

把 MACPro（*Multi-agent Continual Coordination via Progressive Task Contextualization*，TNNLS）的**任务切换设计**迁移到本仓库的 VDN64 框架：研究不同智能体数量变化下的多智能体持续学习。**不移植** MACPro 的注意力 Agent、QMIX Mixer、task-contextualization head 或 probing 机制；不要求地图文件与 MACPro 二进制一致。

参考实现：<https://github.com/lilh76/MACPro>（`main`，只读拷贝；任务表 `src/config/tasks/{marines,sz}.yaml`，地图表 `src/envs/smac/.../smac_maps.py`）。

## 任务设计

| 组 | 顺序 | 地图 | 我方 / 敌方 | episode limit | limit 来源 |
| --- | --- | --- | --- | --- | --- |
| Marines | 1 | `5m_vs_6m` | 5 / 6 | 70 | 仓库既有 SMACv2 配置 |
| Marines | 2 | `13m` | 13 / 13 | 150 | MACPro 地图表（仓库无旧配置） |
| Marines | 3 | `4m` | 4 / 4 | 70 | MACPro 地图表 |
| Marines | 4 | `8m_vs_9m` | 8 / 9 | 120 | 仓库既有 SMACv2 配置 |
| SZ | 1 | `2s1z_vs_3z` | 3 / 3 | 100 | MACPro 地图表 |
| SZ | 2 | `2s3z` | 5 / 5 | 120 | 仓库既有 SMACv2 配置 |
| SZ | 3 | `3s5z` | 8 / 8 | 150 | 仓库既有 SMACv2 配置 |
| SZ | 4 | `2s2z_vs_4s` | 4 / 4 | 100 | MACPro 地图表 |

- 每任务 500,000 环境步（MACPro `change_task_interval`），每组 4 × 500000 = 2M 环境步；不改训练预算。
- episode limit 口径：仓库已有地图配置优先（`8m_vs_9m`=120、`3s5z`=150，不是 MACPro 的 70/100）；四个仓库原本没有配置的地图取 MACPro 地图表值并在此记录。同一任务的 VDN-FT 与 VDN-IGAPR 使用同一张表。
- 兵种组成的期望值来自地图命名约定（`s`=stalker、`z`=zealot、`m`=marine），由 `scripts/macpro_env_check.py` 在真实环境加载后核对；若实际兵种与此表不符，检查脚本报错，需按实测结果修正本表并记录依据。

## 运行环境与地图资源

- 统一由 `drivers/continual/sc2_runtime.py` 解析运行目录：`SC2PATH = <repo>/runtime/SMACv2StarCraftII`，地图目录 `<SC2PATH>/Maps/SMAC_Maps`。这与 `drivers/continual/train.py` 为所有持续学习实验设置的 `SC2PATH` 完全相同；`scripts/install_macpro_maps.py`、`scripts/macpro_env_check.py`、`scripts/macpro_smoke.py`、`scripts/launchers/macpro.py` 以及训练驱动都通过同一个函数取路径并打印实际值。
- 脚本不下载、不安装 StarCraft II；运行目录缺失时只报告错误。
- 地图仓库副本：`vendor/smacv2/smacv2/env/starcraft2/maps/SMAC_Maps/`；八张任务地图都在仓库内。安装脚本只把缺失文件复制到解析出的地图目录，绝不覆盖已有文件（既有 `8m_vs_9m.SC2Map` 保持仓库版本，不替换成 MACPro 版本）。
- 静态 `--suite smac` 仍使用 `runtime/StarCraftII`，行为不变。

```sh
# 只报告（不启动 SC2）：仓库副本、运行目录、缺失文件
python scripts/install_macpro_maps.py
# 把缺失地图从仓库复制到运行目录；已存在的文件不动
python scripts/install_macpro_maps.py --apply
```

## 环境参数

| 项目 | 值 | 依据 |
| --- | --- | --- |
| game_version | `4.10` | 现有 SC2 运行环境版本（`docs/PROVENANCE.md` 记录的 4.10 持续学习运行时）；不为对齐 MACPro 更换版本 |
| episode_limit | 见上表 | 仓库既有配置优先，缺配置的地图用 MACPro 地图表 |
| difficulty | `"7"` | 项目 `src/config/envs/sc2.yaml` |
| step_mul | `8` | 项目 `src/config/envs/sc2.yaml` |
| reward | `death_value=10, win=200, defeat=0, only_positive=True, scale=True, rate=20, negative_scale=0.5, sparse=False` | 项目 `src/config/envs/sc2.yaml`，与 MACPro `sc2.yaml` 同值 |
| 观测 | `obs_all_health=True`、`obs_last_action=False`、`obs_timestep_number=False`、无能力噪声、无生成队伍 | 项目配置 + 原始 SMAC 行为（sight 9 / shoot 6，攻击可用性按射程屏蔽） |

运行开始时会打印实际 `SC2PATH`、地图目录与每任务参数，并写入运行目录的 `runtime.json`、`env_info.json`。

## 智能体数量、观测与动作

**每任务真实 `n_agents`，组内固定 I/O 宽度。** 不添加虚拟智能体、不改变 VDN 求和。

- 观测（`MACProSMAC` / `PaddingSpec`）：保留 SMAC 原始分块顺序 `[move][enemy][ally][own]`，实体块补到组内最大实体数：Marines 13/13，SZ 8/8。友军行按全局 agent-id 槽位放置（自身槽位与填充槽位为 0），末尾追加敌方槽位掩码和我方槽位掩码。不对扁平向量末尾统一补零。
- 观测宽度：Marines `4 + 13×5 + 13×5 + 1 + 13 + 13 = 161`；SZ `4 + 8×8 + 8×8 + 4 + 8 + 8 = 152`。两组各自训练独立网络。
- 动作：传统 SMAC 为 `6 + n_enemies`，组内固定 `6 + max_enemies`（Marines 19、SZ 14）；不存在的目标位置在 `avail_actions` 为 0，动作选择、TD target 最大 Q 和 IGAPR 偏好损失都按掩码排除。
- Agent id 编码：`args.agent_id_dim = max_agents`（13/8），组内固定；实际任务只拼前 `n_agents` 行。
- RNN 隐状态：`BasicMAC` 按 batch 实际 `n_agents` 检查/重建；VDN Mixer 求和定义不变。
- 全局 state 每任务保留真实宽度（VDN 不读取），驱动要求 `mixer=vdn`。

## IGAPR 跨智能体数量

复用现有实现（`RankingPreference` TKPR-K1、`PreferenceHistory` 胜负轨迹与参考 Q），算法定义不变。

- 历史池 `success.th` 记录 `task` 与 `layout`（`n_agents`、`n_enemies`、`n_actions`、`obs_shape`、`episode_limit`）；采集时 Q 与动作掩码来自该任务自己的环境。
- `batch_episodes(..., pool=...)` 按池记录的 `n_agents` 重建 `EpisodeBatch`，因此 5 智能体历史能在 13 智能体训练时展开当前策略并比较参考 Q；宽度不一致直接报错。
- 填充动作始终为 `avail_actions=0`，不进入偏好对、参考排序或损失。

## 评估口径

两种方法使用同一协议文件（`configs/continual/macpro/{marines,sz}.json`），因此任务顺序、每任务预算、随机种子、环境参数、评估 episode 数和历史任务评估方式完全一致；只有 `--method` 不同。

- 每阶段末用当前模型评估**全部已见任务**（固定种子，2 × 16 = 32 局/任务）；阶段内每 25k 步评估当前任务一次。
- ACC / BWT / FWT 由 `drivers/continual/macpro_metrics.py` 计算（纯函数，含确定性测试）：ACC 为已见任务胜率等权平均；BWT 为每个旧任务相对其最近一次阶段末的变化，BWT/FWT 为百分点并保留正负号；FWT 只覆盖首次进入阶段大于 1 的任务，以初始未训练模型的胜率为 $b_j$。缺失的已见任务胜率直接报错，不静默跳过。
- 训练随机种子按项目默认 2222/3535 由命令行传入；不修改 ε 调度（`per_task`）、评估频率或种子以迎合 MACPro。

## 项目主方法 IGAPR

使用 `--suite macpro --algorithm vdn_1ff --method tkpr_cpr_simple_truncated_softplus`，协议为 `configs/continual/macpro/{marines,sz}_igapr.json`。配置使用 Top-1 两组、`min_gap=0.5`、截断点 0.5，每次从每个非空旧任务池采样最多 8 条完整成功轨迹。阶段末胜率严格超过旧任务池的历史最佳值时，使用该任务的实际布局重算原轨迹的参考 Q。训练和终评预算沿用本页基线设置，各种子从首任务独立起训。

## 持续学习基线

Marines 和 SZ 各自比较 VDN-FT、VDN-ER、Online EWC、MAS 和全网络 A-GEM。均使用 `--suite macpro --algorithm vdn_1ff --method baseline`，FT 读取原序列配置，其他基线读取 `configs/continual/macpro/{marines,sz}_{er,ewc,mas,agem}.json`。预算、任务顺序和训练中评估用原序列设置，持续学习方法的超参数沿用 TS5-0.5M 配置。

EWC/MAS 从当前地图的 FT 池估计重要性；A-GEM 按历史地图的智能体数量和 state 宽度重建完整回合，同等权重聚合各地图的参考梯度。ER 保留任务均衡的完整回合，数量在当前任务和历史任务之间各占一半，并在历史任务之间等分。各地图按自己的 schema 计算 TD 平方误差，合并后按全部有效转移数归一化，再执行一次优化器更新。

`scripts/evaluate.py --run <路径> --episodes 128` 用最终共享 Agent 分别评估四张地图，保存逐局结果及每张地图的胜率。

## 新增与修改

| 路径 | 内容 |
| --- | --- |
| `drivers/continual/sc2_runtime.py` | 统一 SC2PATH / SMAC 地图目录解析与地图清单（不下载、不创建运行时） |
| `drivers/continual/macpro_maps.py` | 官方任务表、最终 episode limit 及来源、期望兵种组成、环境默认参数、参数表 |
| `drivers/continual/macpro_padding.py` | `PaddingSpec`：观测分块填充、实体掩码、动作补齐（纯 numpy） |
| `drivers/continual/macpro_environment.py` | `MACProSMAC`：传统 SMAC 地图接口，每任务独立创建/关闭，地图文件预检 |
| `drivers/continual/macpro_protocol.py` | MACPro 协议校验 |
| `drivers/continual/macpro_metrics.py` | ACC/BWT/FWT 纯函数定义 |
| `drivers/continual/macpro_train.py` | 每任务 runner/scheme/FT 池 + 共享 VDN/QLearner 驱动；打印并记录 SC2PATH 与参数 |
| `configs/continual/macpro/{marines,sz}.json` | 两组任务协议，两种方法共用 |
| `scripts/launchers/macpro.py`、`scripts/run.py --suite macpro` | 统一启动入口 |
| `scripts/install_macpro_maps.py` | 地图与运行目录检查/补齐（只复制缺失文件） |
| `scripts/macpro_env_check.py` | 真实环境检查：地图、阵容、兵种组成、掩码、动作索引、组内宽度，可选真实 Learner 更新 |
| `scripts/macpro_smoke.py` | 真实 SC2 + IGAPR 短冒烟（两组任务切换、历史读写、偏好损失、含 IGAPR 的梯度更新） |
| `tests/test_macpro_variable_agents.py`、`test_macpro_driver.py`、`test_macpro_runtime.py`、`test_macpro_metrics.py` | 离线测试（不含真实 SC2） |
| `docs/environments/environments.json` | 登记 `macpro_smac` 环境（code_only，待主机验证） |
| `vendor/.../maps/smac_maps.py`、`vendor/.../SMAC_Maps/` | 追加四个 MACPro 地图条目与文件；已有条目/文件未改 |

通用模块的兼容性改造（不改变旧实验 5v5 行为）：`src/controllers/basic_controller.py`、`src/learners/q_learner.py`、`src/learners/{action_set_preference,ranking_preference,selected_frpr,pair_ablation}.py`。

## 启动与真实环境验证

```sh
# 1) 地图与运行目录（先报告，再按需补齐）
python scripts/install_macpro_maps.py
python scripts/install_macpro_maps.py --apply

# 2) 环境/填充/组成检查（不需要训练）
python scripts/macpro_env_check.py --maps-only
python scripts/macpro_env_check.py
python scripts/macpro_env_check.py --suite marines --smoke-updates 2

# 3) 真实 SC2 + IGAPR 冒烟（不启动正式训练）
python scripts/macpro_smoke.py

# 4) 正式训练（两种方法读同一协议）
.venv/bin/python scripts/run.py --suite macpro --algorithm vdn_1ff --method baseline \
  --seed 2222 --run-id macpro_marines_ft_2222 --protocol configs/continual/macpro/marines.json
.venv/bin/python scripts/run.py --suite macpro --algorithm vdn_1ff --method topk_preference \
  --seed 2222 --run-id macpro_marines_igapr_2222 --protocol configs/continual/macpro/marines.json
```

`--dry-run` 只打印计划。每次运行记录 `runtime.json`（SC2PATH、地图目录、参数与 limit 来源）、`transitions.jsonl`（每阶段实际 n_agents/n_enemies/n_actions/episode_limit）、`evaluations.jsonl`、`retention.json`（win_rates/ACC/BWT/FWT）、`action_set_memory/`、`models/`。

## 验证状态

- 已离线验证（不需要 SC2）：填充/掩码、5 与 13 智能体 VDN 前后向与 Mixer、跨 roster IGAPR 历史与损失、脚本化环境的完整驱动（FT、IGAPR 记忆、ACC/BWT/FWT 记录）、ACC/BWT/FWT 确定性数值、地图仓库完整性、安装脚本只补缺失不覆盖、SC2PATH 解析一致性、协议两方法一致性、实验索引识别 `macpro` / `macpro_smac` / 两组序列。索引 `build`/`check` 在临时 worktree 通过（两组序列以 `code_only` 出现）。
- **待 Ubuntu 真实验证**：八张地图加载与兵种组成、episode limit、动作掩码/索引、组内宽度（`macpro_env_check.py`），以及真实 SC2 + IGAPR 六项冒烟（`macpro_smoke.py`）。本机检出没有 SC2 运行时，上述两项未执行，也未用 Fake Environment 代替。
- 未启动完整训练；结果状态需以实际运行产物为准。

## 风险与待确认

- 八张地图的实际兵种组成以主机实测为准；若与地图命名约定不符，`macpro_env_check.py` 会报错并需修正 `COMPOSITION` 表。
- 仓库副本与运行目录可能存在同名不同字节的地图（如 `8m_vs_9m`）：安装脚本不覆盖，检查脚本只校验语义（数量/兵种），不要求 SHA 与 MACPro 一致。
- `13m` 的 5000 局回放池约需 9GB 内存，正式运行前需确认主机余量。
- 实验索引的 `docs/environments/benchmarks.json` 未在本次刷新：重新生成会额外追加 26 条与本改动无关的 branch source 定位（依赖本机分支可见性），应在归档正式结果时统一 `build`/`check`。
- MACPro 官方评估为每 2000 步全任务 32 局；本迁移沿用项目固定种子评估口径，两种方法一致，但不与论文数值逐项可比。
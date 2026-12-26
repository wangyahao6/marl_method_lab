# 论文候选基线与 MACPro 适配

2026-12-26。基于项目骨干提交 `438b6f4`、MACPro 方法分支 `4fb2716` 和 GAC 实验提交 `e61f508`。本分支提供独立运行协议。旧实验、已训练前缀与旧检查点仍按各自版本解释。

## 运行入口

[协议生成器](../scripts/paper_baseline.py) 接受序列、方法和一个新文件名，打印配套启动选项。只生成 JSON。下例只预览，使用示例种子。

```sh
python3 scripts/paper_baseline.py ts4 macpro /tmp/ts4_macpro.json
python3 scripts/run.py --suite smacv2 --algorithm qmix_macpro_attn --method baseline --protocol /tmp/ts4_macpro.json --seed 1111 --run-id preview_ts4_macpro --dry-run
```

| 序列 | Agent | 混合网络 |
|---|---|---|
| ts5、lbf | single_ff_rnn，单前馈 64 + GRU64 | qmix |
| marines、sz、ts4、ts5_var | PIN-Min，实体注意力 + 单前馈 64 + GRU64 | qmix_macpro_attn |

保留各序列模板的训练步数及过程评估。每阶段周期复测已见任务。独立终评 4 个种子各 32 局。阶段末评测按各序列生效配置解释。按实际完成的训练种子报告，不将过程评测与终评合并。生成器从首任务开始运行，普通 FT 前缀缺少各方法专用状态。

| 方法参数 | 实现范围 |
|---|---|
| ft | 任务切换清空 TD 池，沿用网络参数 |
| er | 当前与历史按回合各半。变规模历史 TD 使用历史任务自身的输入和在线、目标混合网络 |
| ewc | MEAL 风格 Q 输出敏感度，正则仅作用于 Agent，混合网络仍由 TD 更新。默认系数 10000，衰减 0.9。论文标明估计方式，不等同策略 Fisher |
| agem | 每旧任务保存 100 局、每次抽 8 局，旧任务梯度等权合并。在裁剪和优化器更新前投影共享 Agent 和可训练 Mixer 梯度 |
| gac | 延迟蓄水池共 10000 个智能体决策，每次最多 64 个。在线和目标贪心动作一致才接受，保留较小间隔的 0.5 倍。历史任务按各自布局从回合开头展开 |
| value_cloning | TD 池最近 1000 局按回报选至多 100 局，固定可行动作 Q 参考，每旧任务每次 8 局。只借用 CLEAR 的克隆思想 |
| macpro | 多头、特征正则、上下文编码、世界模型、任务合并及 CTDE 选头。与其余六个共享单头方法单独说明容量和交互 |

## MACPro 的实现边界

参照 [lilh76/MACPro 950b7a25](https://github.com/lilh76/MACPro/tree/950b7a259eb5fe171dcc8f3e24f5fd1448b92466) 的 src/run.py、src/modules/agents/macpro_attn_agent.py、src/learners/q_learner_macpro_attn.py、src/components/virtual_buffer.py 和 src/config/algs/qmix_macpro_attn.yaml。[上游许可证](../src/modules/mixers/MACPro-LICENSE)。

- [方法主体](../drivers/continual/continual_methods/macpro.py)保存标准 Agent 的 fc2 或 PIN 的完整 head，包含普通动作与攻击评分。共享特征层按上一阶段末参数计算平方距离之和，默认系数 500。头和 Mixer 不计入该项。默认不重置头，任务识别命中时恢复对应头。
- [辅助模块](../drivers/continual/continual_methods/macpro_modules.py)沿用项目移植版的向量输入。按序列最大宽度补齐状态、观测、动作和人数，在个体损失中排除不存在的智能体。PIN 的策略输入仍使用原生实体布局。辅助模块与官方注意力分支的实体编码不同，补零维度可能提示任务规模。论文应称「MACPro（统一骨干适配版）」。
- 两个任务池各达到 32 局后才训练上下文模型。仅使用探测更新产生的中心，避免随机初始化的编码器触发首轮合并。每个已有中心对应头用 32 局识别，最近距离小于该中心平均半径的 1.5 倍时合并。虚拟池总容量 5000 局。
- [选头与恢复](../drivers/continual/continual_methods/routing.py)默认 CTDE。多中心时每次评测先额外探测 20 局，每个决策随机选择一个历史头，每个智能体从探测结果中选最近的中心。真实标签只用于统计准确率。探测采用累计步数的探索率，训练探索率按项目协议重启。无足够中心时记录实际回退模式。独立终评加载对应 continual_method.th。
- 分开报告训练步数、任务识别和评测探测步数、头数、辅助网络、历史池容量及运行时间。识别开销见 continual_task_updates.jsonl 的 identify_rollouts / identify_steps，探测开销见 evaluations.jsonl 与终评中的 macpro_probe_episodes / macpro_probe_steps。探测局不计入正式胜率。Oracle 只能作诊断。默认正则系数未针对两套新骨干选优。

## 验证范围

[单元测试](../tests/test_macpro_method.py)和[骨干与驱动测试](../tests/test_paper_baselines.py)覆盖异构头、混合规模探测、历史梯度、任务切换、已见任务周期复测及独立终评。SMAC 使用模拟环境，LBF 使用项目环境短测试。离线检查无法证明真实地图兼容性、GPU 显存充足或任何性能结论。

# CPR-Simple：C末参考更新与D阶段偏好漂移（离线）

单TS5顺序、训练种子2222/3535。只读既有模型、成功池和日志；CPU推理，无环境、训练或参数更新。对照为自身策略采集PerTask8。A/B/C每任务全部100条轨迹，按seed/index/length及全部环境数据张量SHA匹配，确认两方法轨迹完全相同，且Simple original_q_values逐元素等于PerTask8静态old_q_values；不按池索引推测来源。

## 数据审计与边界

每方法每种子仅有B/C/D/E阶段末checkpoint。D内25%/50%/75%模型缺失，因此主图仅C末与D末两个实际端点，连接线不是中间测量。CSV还提供B/E模型在同一固定状态与D初目标上的回顾性诊断；这些不是B/E原生训练时的辅助数据或目标。

只有当前success.th，Simple保留original_q_values与Q更新日志。按真实任务门控和checkpoint可还原D初参考；当前池的reference_q_phase若恰为C，使用真实保存Q；若后来被D/E覆盖则只能重构。重构Q与同一模型再计算一致是构造恒等，不能独立证明原C末保存正确。C自身池是新建，不是历史任务刷新。

未保存这四个运行的D期TD ReplayBuffer/TD minibatch。无法在所选checkpoint重算相同TD经验梯度；不拿历史成功轨迹、其他阶段经验或随机数据冒充TD。梯度CSV只提取训练时真实同一次更新监控的Agent TD与加权偏好梯度范数、比值和余弦；跨方法TD minibatch不相同，不能据此作配对因果比较。

实际检查点路径见checkpoint_audit.csv；原始文件完整SHA见source_manifest.json。四运行均无D内中间模型及D TD经验文件；不能补造相应曲线/固定TD梯度。Simple的C末更新快照仅两个B池仍以当前success.th保留；3535/A已覆盖为E末参考，原C末值不再可直接读取。C池原始Q保留，属C末新建证据；2222/A原始Q保留，属门控失败的旧目标。

## 补充分母与代码核验

已核对两训练commit与当前分析所用损失/Pair构造/掩码/RNN展开/MAC/Agent定义的AST完全一致（code_definition_audit.csv）。固定原始集合及交集下，两方法的有效Pair/状态数逐任务一致；总体loss核验为有效任务等权平均，未按Pair数合并归约。更新一致率与漂移Flip沿用原生“唯一参考Top-1”决策分母；Q更新日志自身的变化率使用全部>=2合法动作决策，不直接与Flip相减。梯度范数比为各真实更新ratio的平均，不是平均范数之比。Gap直方图按A/B/C全部决策状态加权（C是新建池，前后相同）；各接受更新任务的分布单独列在CSV和表格。

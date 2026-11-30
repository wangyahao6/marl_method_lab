# 第一阶段 Prefix 注册与复用

`scripts/run.py` 在现有调度器放行后，为 VDN Action Preference 的 `shared-prefix/shared-branch` 及 TS3 的 `prefix/branch` 查找匹配的第一阶段。TS3 以组 `N` 生成第一阶段。省略 `--parent` 的分支可以复用已验证的 Prefix，也可以在同一个获准的运行内生成它。命令仍需显式提交，`--dry-run` 只打印拟采用的解析模式。

```sh
python3 scripts/run.py --suite vdn_action_set --algorithm vdn --method topk_preference \
  --protocol configs/continual/action_preference/szc/szc_vdn64_tkpr_k1_shared.json \
  --seed 3535 --run-id example-tkpr-branch --preference-role shared-branch --dry-run

python3 scripts/run.py --suite ts3 --algorithm qmix --method baseline \
  --protocol configs/continual/neuron_protection/softprotect/ts3_agent_3535.json \
  --seed 3535 --run-id example-ts3-branch --ts3-role branch --dry-run
```

单独请求 `shared-prefix` 或 `prefix` 时，未命中在指定 run ID 下生成第一阶段。命中时该 run ID 创建一个指向原运行的目录链接，已有调度依赖和 `--parent` 路径仍可使用。链接的源记录保留实际训练的 run ID。自动分支未命中时，第一阶段使用同级的 `<run-id>.stage0`，后续分支使用请求的 run ID。重试使用新的 run ID，以保留已有的失败记录。

## 指纹与验证

统一 SHA-256 计算使用键排序的紧凑 JSON。包括以下内容：

- Prefix 类型与状态格式、规范版本、种子、算法、第一阶段任务与阵容、训练阈值、探索和阶段边界规则。
- 合并后的 Agent、MAC、Mixer、网络宽度、优化器和 TD 超参数。环境部分保留实际环境适配器、地图、阵容、SC2 版本和环境参数。已安装的匹配地图按内容校验，Python、PyTorch、NumPy、环境包和设备运行设置也进入指纹。
- Action Preference 的旧 Q 与原始胜负轨迹格式、采集 seed 偏移、局数上限及目标胜局数。共享阶段仍按原有普通 TD 训练，使用固定 raw old-Q 采集器。TS3 保留其续训 ReplayBuffer 类型、FIFO 筛选、筛选选项和 CHI 固定探针契约。
- 现有评价所需的设置，以及生成和恢复路径上的关键源码哈希。源码清单按对应驱动、环境适配、SC2 包装、网络、Learner、回放、探索、采集和检查点维护。哈希覆盖这些关键文件，文件内与前缀无关的改动也会保守地使已有指纹失效。

后来阶段的任务、阵容与预算可以变化。TKPR 的 K、min-gap、CPR 门槛、偏好采样额度和 Refresh 更新配置只用于后续分支。Action Preference 的 FT 和 ER 分支可共用同一个 `full_shared_prefix` 产物，回放恢复和切换仍由各自原逻辑执行。TS3 若改变第一阶段实际使用的 ReplayBuffer 或筛选产物契约，需要新前缀。Action Preference 的普通和 full 状态、TS3 的续训状态分别匹配。

TS3 TRHR factorial 的指纹包含 `N` 组实际使用的 `state_weighted_screening`。该设置默认为 `true`，显式配置为 `false` 时会生成不同的指纹。

跨序列复用仍用子实验自己的完整协议。原父运行与子实验的未来任务或阵容不同且需要计算 FWT 时，按子协议使用已保存的初始模型及阶段末模型补测参考；原来第一阶段的端点与历史产物继续引用源运行。

## 注册与历史兼容

同一主机及共享文件系统上的启动器默认使用 `runtime/prefix_registry.json`。多个检出若各有独立 runtime，可指向同一个 `MARL_PREFIX_REGISTRY` 绝对路径。注册表按指纹保存实际父运行路径，独立清单保存在父运行的 `prefix_registry_manifest.json`。每个指纹有独立进程锁，锁内查找、生成并注册；原子替换注册表时另用短锁，防止不同指纹同时更新时丢记录。目录链接要求运行主机允许创建符号链接。

命中时检查清单的版本和指纹、训练终态、第一阶段边界、检查点、恢复状态、回放或历史文件。每个必要文件核对大小与 SHA-256。未命中时调用既有驱动，只有进程成功退出、训练状态完成、实际配置和启动源码记录匹配且产物齐全才写清单。注册表丢失记录时可从已写好清单的运行目录恢复索引。历史轨迹采集报告中的胜局短缺保留原义，齐全的产物不代表达到目标胜率。

注册本地可信的 PyTorch 产物时会核对 ZIP 成员的 CRC，在 CPU 上试加载，并检查恢复所需字段和回放类型。通过后在清单记录 `artifact_validation_version`。当前验证版本的清单在复用时继续核对身份、终态、文件大小与 SHA-256。缺少标记或使用旧验证版本的清单在首次复用时补做完整验证，通过后原子更新标记。TS3 恢复环境分布后会采用子协议显式提供的阵容表，同时保留父前缀的环境随机数状态。

显式 `--parent` 优先。带本版清单的父运行走同一指纹和文件校验；旧运行保留手动路径，核对可追溯的阶段配置、状态与所需产物，仍由原驱动执行对应恢复检查。旧版记录缺乏可验证的本版指纹与运行时信息，自动检索不会猜测这些信息，也不会回写旧结果。多阶段回访、外部固定参考池、pair-reference、TS3 非第一阶段续训及其他套件继续使用各自已有流程。

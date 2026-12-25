# VDN 网络骨架索引

[architectures.json](architectures.json)登记共享循环 Agent 与 VDN Mixer 的骨架，复用现有 [Catalog](../results/catalog.json)、[运行索引](../results/run_index.csv)与[环境／任务索引](../environments/README.md)。`build`从运行记录自动更新运行数及种子，不手工维护第二份统计。

当前标准 VDN 使用 `vdn_h64`。表中的其他骨架仅供历史索引核对，复现需切换至原提交。

| architecture_id | Agent / 主干前向路径 | H | 配置入口 |
| --- | --- | --- | --- |
| `vdn_2ff_h64` | `rnn` / Linear → ReLU → ActivateLayer → Linear → ReLU → GRUCell → Q head | 64 | 历史版本的 `vdn.yaml`，已停用 |
| `vdn_1ff_h64` | `single_ff_rnn` / Linear → ReLU → ActivateLayer → GRUCell → Q head | 64 | 历史版本，含激活门 |
| `vdn_h64` | `single_ff_rnn` / Linear → ReLU → GRUCell → Q head | 64 | `vdn.yaml`（`vdn_1ff` 为兼容别名） |
| `vdn_1ff_h128` | `single_ff_rnn` / Linear → ReLU → ActivateLayer → GRUCell → Q head | 128 | 历史版本的 `vdn_1ff_128.yaml`，已停用 |

H 同时是前馈层和 GRU 的隐藏维度。当前标准 Agent 不包含激活门。历史运行按其源码归类，旧检查点不迁移。

## 架构与方法身份

`run_index.csv`新增 `architecture_id`、`agent_type`、`hidden_dim`、`mixer_type`、`architecture_source`。其中 `architecture_source`为 JSON，记录配置证据位置、记录的代码提交、核对的源码路径和哈希、匹配依据及未知原因。

VDN 的 `algorithm`统一为 `vdn`；原配置选择器 `vdn`／`vdn_1ff`／`vdn_1ff_128`保存在新增的 `algorithm_config`。`method_id`仍表示 baseline、topk_preference、tkpr_refresh 等实际方法；`method`仍保留原公开标签。

`method_identity_version=2`的 `method_variant_id`不再包含 Agent、隐藏维度、Mixer 或网络配置别名。同方法、同已记录训练／方法设置在不同骨架上使用相同 variant。原有偏好参数、K/gap、干预组、优化器／学习率、FT/ER 回放与探索设置仍保留，避免将已有实质差异合并。相同 variant 不意味着协议、预算、源码或环境可比，比较时仍应匹配相应字段。版本 2 会重新生成派生 variant ID；历史 `runs.csv`、配置、协议及结果不改写。

## 历史证据与未知策略

解析顺序是已有生效配置中的 `agent`、`rnn_hidden_dim`、`mixer`、`mac`，再核对该运行记录的 Git 提交中的 Agent 注册绑定、实际前向主干与 Mixer 实现。配置入口仅说明标准入口，不用于猜测历史运行。相同结构换一个 YAML 名称仍是同一骨架；同名配置中字段被覆盖时按生效字段核对。缺失宽度时不按当前默认值补成 64。

解析器版本 4 先根据启动提交的主干签名区分同名的单层 64 维模型，再核对 Agent、注册表、VDNMixer 的源码。仅旧结构需要核对 ActivateLayer 的导入和实现。

版本 3 修复 Python 3.8 的两处实际兼容问题：注册表下标是 `ast.Index(value=...)`，须先解包再做字面量校验；`ast.dump`在不同 Python 版本对 `None`等可选字段的输出格式不同，不能直接作为跨版本签名。新签名按 AST 节点类型与字段生成固定顺序 JSON，归一化等价的 Index 包装、空 type_params 和可选 None 字段，仍保留全部既定源码覆盖范围。登记签名从原有固定参考提交重新生成，未修改网络代码。Agent 注册键、类名、导入模块及真实实现匹配要求不变；动态键仍被拒绝。

缺少必要字段、控制器未知、代码版本不可访问、注册绑定不同、实现签名不认识或同一运行的结构证据冲突时，`architecture_id=unknown`，原因保留在 `architecture_source`。已知的 Agent／宽度／Mixer 字段仍可保留。QMIX 和单智能体 DQN 不属于这些 VDN 骨架，不强行分配相近的 VDN ID。未解析的 VDN 记录还会进入 `index_audit.json`。

`source_verification=git_commit_only`表示仅有生效配置和启动 Git 版本证据。本次继承的冻结元数据没有保存启动源码哈希／源码归档内容，因此不能据此证明当时没有未提交改动或运行时动态替换。生成器不会把当前工作区源码当作历史源码。新模型需三个组件的启动哈希一致，历史带门模型需四个。历史快照不补写。

这是骨架分类，不是模型权重验证、Prefix 恢复验证或完整动态调用图验证。自定义 MAC、动态 monkey patch、归档外的运行时改动及未登记的新骨架需要补充实际证据，不能用目录名或算法选择器替代。

## 查询与覆盖

在仓库根目录执行，均只读索引，不导入 PyTorch／环境、不启动训练：

```sh
python3 scripts/experiment_index.py build
python3 scripts/experiment_index.py check
# 只有显式需要本机记录时使用；对应 check 也需同一参数
python3 scripts/experiment_index.py build --include-local
python3 scripts/experiment_index.py check --include-local
python3 scripts/experiment_index.py architectures
python3 scripts/experiment_index.py architectures --architecture vdn_1ff_h128
python3 scripts/experiment_index.py query --architecture vdn_1ff_h64 --method tkpr --seed 3535
python3 scripts/experiment_index.py query --architecture vdn_2ff_h64
python3 scripts/experiment_index.py matrix architecture-method
python3 scripts/experiment_index.py matrix architecture-environment --coverage complete_result
python3 scripts/experiment_index.py matrix seed-coverage --architecture vdn_1ff_h128
```

默认 build/check 仅使用仓库内记录和固定 Git 提交，不扫描本机 worktree。运行快照及派生索引中的主机、位置使用稳定逻辑别名，见[脱敏与生成规则](../environments/README.md)。

`architectures`包含定义、全部已记录种子及 run_id；`query --architecture`返回对应完整运行行，包含失败与前缀，可继续组合环境、Benchmark、方法、种子和实验筛选。`show RUN_ID`也显示架构字段和源码证据。

架构矩阵包含登记骨架，即使某格没有运行；未登记的网络保留单独 `unknown`行，不挤入 VDN 骨架。默认排除共享前缀与 pair-reference，可用 `--include-prefix`查看。`reported_completed`计来源报告的完成运行，`complete_result`只计有完整公开端点的运行；每格另列 observed_runs、failed_runs 和完成运行 ID。0 表示索引没有相应记录，不是零性能，也不证明从未执行。

## PIN 输入深度消融（SMAC 序列）

原始 PIN 保持默认 `pin_pre_gru_layers=3`（192→384→384→192）；协议中显式指定
`architecture: "pin"` 和 `pin_pre_gru_layers: 1` 时，只将 GRU 前块替换为 192→192 的线性层。
实体注意力、GRU64、共享输出头及 Mixer 不变。该块参数从 295,872 减至 37,056（减少 258,816）。
两种深度需各自从头训练共享首任务前缀；固定配置、源码提交和独立评估口径，不混用检查点。

### PIN-Min (opt-in SMAC sequence)

Set `architecture: pin` and `pin_minimal: true` (omit `pin_pre_gru_layers`). The three entity summaries and attention are unchanged; the fusion is a single Linear(192,64)+ReLU into GRU64, the entity embedding is Linear(entity_width+1,64)+ReLU, fixed actions use Linear(64,6), and each entity action uses a shared Linear(128,64)+ReLU+Linear(64,1). The nonlinear entity scorer preserves history-conditioned relative scores. Default PIN and PIN-Slim retain their respective existing checkpoint formats; PIN-Min uses fresh prefixes.

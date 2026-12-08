"""Aggregate TS5 pair counts over matched seeds and full episodes."""
from pathlib import Path
import subprocess

import numpy as np

from analyze import BINS, BOOTSTRAPS, BOOTSTRAP_SEED, COUNTS, FAMILIES, NEAR_TIE, SEEDS, TASKS
from analyze import directed_tasks, json_write, read, write_csv


def divide(num, den):
    return np.divide(num, den, out=np.full(np.shape(den), np.nan), where=den != 0)


def rates(counts, variant="primary"):
    den = counts[..., 0] - counts[..., 1]
    num = counts[..., 5]
    if variant == "exclude_target_near":
        den = den - counts[..., 3]
        num = num - counts[..., 4]
    elif variant == "exclude_source_ties":
        den = den - counts[..., 2]
    return divide(num, den)


def mean_finite(values, axis, weights=1):
    valid = np.isfinite(values)
    return divide(np.sum(np.where(valid, values, 0) * weights, axis=axis),
                  np.sum(valid * weights, axis=axis))


def interval(values):
    finite = values[np.isfinite(values)]
    if not len(finite):
        return None, None
    return tuple(float(x) for x in np.percentile(finite * 100, [2.5, 97.5]))


def percentage(value):
    return float(100 * value) if np.isfinite(value) else None


def boot(counts, datasets):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    seed_weights = rng.multinomial(2, [0.5, 0.5], size=BOOTSTRAPS)
    weights = seed_weights.reshape(BOOTSTRAPS, 2, 1, 1, 1)
    by_bin = np.full((BOOTSTRAPS, 5, 5, len(BINS), len(FAMILIES)), np.nan)
    contrasts = np.full((BOOTSTRAPS, 5, 5, len(FAMILIES)), np.nan)
    for t, dataset in enumerate(datasets):
        episode_weights = np.zeros((BOOTSTRAPS, 128))
        blocks = np.array([episode["seed"] for episode in dataset["episodes_manifest"]])
        for block in np.unique(blocks):
            idx = np.flatnonzero(blocks == block)
            episode_weights[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)),
                                                      size=BOOTSTRAPS)
        # The same episode draw applies to all sources and both training seeds for this trajectory task.
        rep = episode_weights @ counts[t].reshape(128, -1)
        raw_rates = rates(rep.reshape(BOOTSTRAPS, *counts[t].shape[1:]))
        by_bin[:, t] = mean_finite(raw_rates, axis=1, weights=weights)
        deltas = raw_rates[..., -1, :] - raw_rates[..., 0, :]
        contrasts[:, t] = mean_finite(deltas, axis=1, weights=weights[..., 0])
    return by_bin, contrasts


def group_masks(rosters):
    has_overlap = np.zeros((5, 5), dtype=bool)
    for t, target in enumerate(TASKS):
        for s, source in enumerate(TASKS):
            has_overlap[t, s] = any(a and b for a, b in zip(rosters[source]["ally"], rosters[target]["ally"]))
    pairs = ~np.eye(5, dtype=bool)
    return {"all": pairs, "overlap": pairs & has_overlap, "disjoint": pairs & ~has_overlap}


def summarize(base, plan, history, counts, top1, datasets, experts, signature):
    smoke = read(base / "smoke.json")
    if not smoke["verified"]:
        raise ValueError("Fixed-history smoke check is required")
    state_distribution = plan.get("state_distribution", "target")
    masks = group_masks(signature["task_rosters"])
    totals = counts.sum(axis=1)
    top_totals = top1.sum(axis=1)
    if np.any(totals[..., 5] > totals[..., 0] - totals[..., 1]):
        raise ValueError("More agreements than eligible pairs")
    point = rates(totals)
    point_combined = mean_finite(point, axis=1)
    complete_bins = bool(np.isfinite(point[..., 0][masks["all"][:, None, :].repeat(2, axis=1)]).all())
    boot_rates, boot_diffs = boot(counts, datasets)
    pair_rows, episode_rows, matrices = [], [], []
    matrices_by_seed = rates(totals.sum(axis=3))[..., 0]  # trajectory task, seed, other task
    seed_top1 = divide(top_totals[..., 0], top_totals[..., 1])

    for t, panel in enumerate(TASKS):
        for j, other in enumerate(TASKS):
            if panel == other:
                continue
            source, target = directed_tasks(panel, other, state_distribution)
            overlap = bool(masks["overlap"][t, j])
            for s, seed in enumerate(SEEDS):
                for b, label in enumerate(BINS):
                    item = totals[t, s, j, b, 0]
                    pair_rows.append(dict(source=source, target=target, unit_overlap=overlap, seed=seed, gap_bin=label,
                        **dict(zip(COUNTS, map(int, item))), eligible_pairs=int(item[0] - item[1]),
                        agreement_pct=percentage(point[t, s, j, b, 0]), ci_low_pct=None, ci_high_pct=None,
                        overall_top1_agreement_pct=percentage(seed_top1[t, s, j])))
                for e, episode in enumerate(datasets[t]["episodes_manifest"]):
                    for b, label in enumerate(BINS):
                        item = counts[t, e, s, j, b]
                        row = dict(source=source, target=target, unit_overlap=overlap, training_seed=seed,
                            rollout_seed=episode["seed"], episode=episode["index"], length=episode["length"],
                            won=episode["won"], state_task=panel, episode_agent_decisions=int(top1[t, e, s, j, 1]),
                            episode_top1_agreements=int(top1[t, e, s, j, 0]), gap_bin=label)
                        for family, numbers in zip(FAMILIES, item):
                            prefix = "" if family == "all" else family + "_"
                            row.update({prefix + k: int(v) for k, v in zip(COUNTS, numbers)})
                        episode_rows.append(row)
            for b, label in enumerate(BINS):
                item = totals[t, :, j, b, 0].sum(axis=0)
                low, high = interval(boot_rates[:, t, j, b, 0])
                pair_rows.append(dict(source=source, target=target, unit_overlap=overlap, seed="mean", gap_bin=label,
                    **dict(zip(COUNTS, map(int, item))), eligible_pairs=int(item[0] - item[1]),
                    agreement_pct=percentage(point_combined[t, j, b, 0]), ci_low_pct=low, ci_high_pct=high,
                    overall_top1_agreement_pct=percentage(mean_finite(seed_top1[t, :, j], axis=0))))

    matrix = mean_finite(matrices_by_seed, axis=1)
    source_target_matrix = matrix if state_distribution == "source" else matrix.T
    for s, source in enumerate(TASKS):
        matrices.append(dict(source=source, **{target: percentage(source_target_matrix[s, t])
                                              for t, target in enumerate(TASKS)}))
    summaries = []
    variants = ("primary", "exclude_target_near", "exclude_source_ties")
    for group, mask in masks.items():
        for f, family in enumerate(FAMILIES):
            for variant in variants if family == "all" else ("primary",):
                raw = rates(totals[..., f, :], variant)
                equal_seed = mean_finite(raw, axis=1)
                deltas = raw[..., -1] - raw[..., 0]
                for seed, values, differences in [
                    *[(seed, raw[:, i], deltas[:, i]) for i, seed in enumerate(SEEDS)],
                    ("mean", equal_seed, mean_finite(deltas, axis=1)),
                ]:
                    infer = variant == "primary" and seed == "mean"
                    for b, label in enumerate(BINS + ("high_minus_low",)):
                        is_difference = label == "high_minus_low"
                        by_pair = differences[mask] if is_difference else values[..., b][mask]
                        val = percentage(mean_finite(by_pair, axis=0))
                        lo = hi = None
                        if infer:
                            reps = (boot_diffs[..., f] if is_difference else boot_rates[..., b, f])[:, mask]
                            lo, hi = interval(mean_finite(reps, axis=1))
                        summaries.append(dict(group=group, action_family=family, variant=variant, seed=seed,
                            gap_bin=label, directed_pairs_with_data=int(np.isfinite(by_pair).sum()),
                            estimate_pct_or_pp=val, ci_low_pct_or_pp=lo, ci_high_pct_or_pp=hi,
                            positive_directed_pairs=int((by_pair > 0).sum()) if is_difference else None))
    if len(pair_rows) != 300 or len(episode_rows) != 25600 or len(matrices) != 5:
        raise ValueError("Unexpected result row count")
    write_csv(base / "cross_task_agreement.csv", pair_rows)
    write_csv(base / "gap_agreement_by_bin.csv", summaries)
    write_csv(base / "task_agreement_matrix.csv", matrices)
    write_csv(base / "per_episode.csv", episode_rows)

    report_audit = dict(
        analysis_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=plan["repo"], text=True).strip(),
        analysis_sources={name: history.sha(Path(__file__).with_name(name))
                          for name in ("analyze.py", "summarize.py")},
        historical_helper_sha256=plan["historical_helper_sha256"], compatible_input=signature,
        state_distribution=state_distribution, episodes_per_task=128, directed_pairs={group: int(mask.sum()) for group, mask in masks.items()},
        training_seeds=SEEDS, models=experts, datasets=datasets, smoke=smoke,
        bootstrap=dict(replicates=BOOTSTRAPS, seed=BOOTSTRAP_SEED, interval_type="percentile_95",
            resampling="shared training seed draw across all tasks; shared complete episode draws within trajectory task and collection seed block"),
        tie_counts=dict(zip(COUNTS, map(int, totals[..., 0, :].sum(axis=(0, 1, 2, 3))))),
        near_tie_threshold_normalized=NEAR_TIE,
        mean_top1_agreement_pct={group: percentage(mean_finite(mean_finite(seed_top1, 1)[mask], 0))
                                 for group, mask in masks.items()},
        checks=dict(primary_bins_complete=complete_bins, effective_decisions_match_historical=True,
                    collector_actions_match_all_decisions=True, per_episode_rows=len(episode_rows),
                    per_directed_pair_rows=len(pair_rows)),
    )
    json_write(base / "audit.json", report_audit)
    plot_results(base, matrices, summaries)
    report(base, summaries, report_audit)


def summary_row(rows, group, label, *, seed="mean", family="all", variant="primary"):
    row, = [r for r in rows if (r["group"], r["gap_bin"], r["seed"], r["action_family"], r["variant"])
            == (group, label, seed, family, variant)]
    return row


def plot_results(base, matrices, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = np.array([[row[task] for task in TASKS] for row in matrices], dtype=float)
    fig, ax = plt.subplots(figsize=(5.9, 5), constrained_layout=True)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#e7ebef")
    image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=100)
    ax.set(xticks=range(5), xticklabels=list(TASKS), yticks=range(5), yticklabels=list(TASKS),
           xlabel="Target task", ylabel="Source task", title="TS5 cross-task pair agreement")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:.1f}" if np.isfinite(value) else "—", ha="center", va="center",
                color="white" if np.isfinite(value) and value < 48 else "#141920")
    fig.colorbar(image, ax=ax, label="Agreement (%)")
    fig.savefig(base / "task_agreement_matrix.png", dpi=180)
    plt.close(fig)

    def curves(filename, groups):
        fig, ax = plt.subplots(figsize=(7.7, 4.6), constrained_layout=True)
        for group, label, color in groups:
            data = [summary_row(rows, group, b) for b in BINS]
            vals = np.array([r["estimate_pct_or_pp"] for r in data], dtype=float)
            lo = np.array([r["ci_low_pct_or_pp"] for r in data], dtype=float)
            hi = np.array([r["ci_high_pct_or_pp"] for r in data], dtype=float)
            ax.plot(range(5), vals, marker="o", linewidth=2, color=color, label=label)
            ax.fill_between(range(5), lo, hi, color=color, alpha=0.15)
        ax.set(xticks=range(5), xticklabels=(*BINS[:-1], "≥1.5"),
               xlabel="Normalized source Gap", ylabel="Pair agreement (%)")
        ax.grid(axis="y", alpha=0.23)
        ax.legend(loc="best", frameon=False)
        fig.savefig(base / filename, dpi=180)
        plt.close(fig)

    curves("gap_agreement.png", [("all", "All 20 directed task pairs", "#186587")])
    curves("unit_overlap_comparison.png", [("overlap", "Shared unit type (10)", "#186587"),
                                           ("disjoint", "No shared unit type (10)", "#a64a1d")])


def report(base, rows, audit):
    def fmt(x, pattern):
        return "—" if x is None else format(x, pattern)

    def contrast(row):
        estimate = fmt(row["estimate_pct_or_pp"], "+.2f")
        lo, hi = row["ci_low_pct_or_pp"], row["ci_high_pct_or_pp"]
        return estimate if lo is None or hi is None else f"{estimate} [{lo:+.2f}, {hi:+.2f}]"

    labels = {"all": "全部", "overlap": "有共同单位", "disjoint": "无共同单位"}
    comparison = []
    for group, label in labels.items():
        low, high, delta = [summary_row(rows, group, b) for b in (BINS[0], BINS[-1], "high_minus_low")]
        both = [summary_row(rows, group, "high_minus_low", seed=s)["estimate_pct_or_pp"] for s in SEEDS]
        comparison.append(
            f"| {label} | {delta['directed_pairs_with_data']} | {fmt(low['estimate_pct_or_pp'], '.2f')} | "
            f"{fmt(high['estimate_pct_or_pp'], '.2f')} | {contrast(delta)} | "
            f"{fmt(both[0], '+.2f')} / {fmt(both[1], '+.2f')} | {delta['positive_directed_pairs']} |")
    curves = []
    for group, label in labels.items():
        values = [summary_row(rows, group, b)["estimate_pct_or_pp"] for b in BINS]
        curves.append(f"| {label} | " + " | ".join(fmt(v, ".2f") for v in values) + " |")

    model_rows = []
    for model in audit["models"]:
        model_rows.append(f"| {model['task']} | {model['seed']} | {model['t_env']:,} | "
                          f"{model['wins']}/{model['eval_episodes']} | {100*model['win_rate']:.2f}% | "
                          f"`{model['run_id']}` |")
    data_rows = [f"| {d['task']} | {d['analyzed_episodes']} | {d['wins']} | {d['effective_agent_decisions']:,} | "
                 f"{d['collector_top1_matches']:,} |" for d in audit["datasets"]]
    family_rows = []
    for family in FAMILIES[1:]:
        for group in ("all", "disjoint"):
            row = summary_row(rows, group, "high_minus_low", family=family)
            family_rows.append(f"| {family} | {labels[group]} | {row['directed_pairs_with_data']} | {contrast(row)} |")
    sensitivity = []
    for group in labels:
        near = summary_row(rows, group, "high_minus_low", variant="exclude_target_near")["estimate_pct_or_pp"]
        ties = summary_row(rows, group, "high_minus_low", variant="exclude_source_ties")["estimate_pct_or_pp"]
        sensitivity.append(f"| {labels[group]} | {audit['mean_top1_agreement_pct'][group]:.2f}% | "
                           f"{fmt(near, '+.2f')} | {fmt(ties, '+.2f')} |")

    conclusions = []
    for group in ("all", "disjoint"):
        values = [summary_row(rows, group, b)["estimate_pct_or_pp"] for b in BINS]
        delta = summary_row(rows, group, "high_minus_low")
        change = delta["estimate_pct_or_pp"]
        subject = "全部有向任务对" if group == "all" else "无共同单位类型的有向任务对"
        if change is None:
            conclusions.append(f"- {subject}缺少高低档共有数据，无法计算差值。")
            continue
        direction = "高于" if change > 0 else "低于" if change < 0 else "等于"
        uncertainty = ("区间包含零" if delta["ci_low_pct_or_pp"] <= 0 <= delta["ci_high_pct_or_pp"]
                       else "区间全为正" if delta["ci_low_pct_or_pp"] > 0 else "区间全为负")
        trend = ("五档一致率逐档上升"
                 if all(a is not None and b is not None and a < b for a, b in zip(values, values[1:]))
                 else "五档一致率没有逐档上升")
        conclusions.append(f"- {subject}中，最高 Gap 档一致率{direction}最低档，差值为 "
                           f"**{change:+.2f} 个百分点**。{uncertainty}，{trend}。")

    def block(lines):
        return "\n".join(lines)

    source_panel = audit["state_distribution"] == "source"
    heading = "TS5 源任务状态下的跨任务动作偏好一致性" if source_panel else "TS5 跨任务 Gap 与动作偏好一致性"
    panel = "源" if source_panel else "目标"
    protocol = ("同一有向任务对中，两策略在源任务的固定轨迹上评价，并以源策略的 Q 差分箱。"
                if source_panel else "同一有向任务对中，两策略在目标任务的固定轨迹上评价，并以源策略的 Q 差分箱。")
    (base / "README.md").write_text(f"""# {heading}

{block(conclusions)}

这项分析检验源任务策略的 Gap 能否预测目标任务专家对同一合法动作对的排序方向，直接对应 IGAPR 用 Gap 选择动作偏好的依据。测量范围为 TS5 固定轨迹上的排序一致性。共享环境几何、动作语义和相同训练机制仍可能产生一致排序。跨任务在线胜率、训练迁移收益与 Gap 筛选的因果效应需要各自的证据。

## 实验设计

{protocol}

A=5S、B=5Z、C=5C、D=2S3Z、E=2Z3C，双方镜像阵容。每个任务两条训练种子（2222、3535），各以 VDN64 单前馈层 RNN 在单个任务上训练 1M 环境步，保留整局越过预算的实际终点。A 复用两个共享前缀，归档源码的共享前缀训练明确禁用偏好损失，执行记录只包含 A。B–E 使用 `vdn_action_set` 的 VDN-FT baseline，各从初始模型开始。自身胜率使用各自阶段末贪婪评估的 128 局。

A–D 沿用[历史 Top-1 翻转](https://github.com/wangyahao6/marl_method_lab/blob/59bcfaf/docs/results/behavioral-analysis/ts5-historical-top1-flip/README.md)的归档轨迹。E 使用同一 2M/阶段 VDN-FT 采集运行的 E 末检查点和同一协议补采。每任务四个评估种子块，每块 32 局，保留胜败。轨迹分布由 VDN-FT 采集策略决定。网络独立从零隐藏状态展开，同步输入完整观测、实际上一动作和 Agent ID。核对 92 维观测、5 个智能体和 11 个动作的布局。排除 bootstrap、填充、终止后的时间步及少于两个合法动作的智能体决策。

枚举每个有效决策的合法无序动作对。每对的源 Gap 为源 Q 差绝对值除以源策略合法 Q 的总体标准差，分母下限为 0.1，复用 SZC 的 [归一化尺度与分箱](../szc-vdn64-greedy-action-agreement/README.md)。SZC 的 Gap 针对 Top-1 与 Top-2，本次分子覆盖所有合法动作对。目标精确 Q 并列排除，目标非零归一化差不超过 0.001 的近并列保留并单列敏感性。源精确并列在主口径按方向不一致计数。Top-1 取合法最大 Q，同分取最小动作索引。

每个有向任务对在每个训练种子内用一致数除以有效对数，先等权平均两个训练种子，再等权平均有向任务对。配对 Bootstrap 使用 4,000 次重复，全矩阵共用每次训练种子抽样，同一{panel}任务内的所有比较共用完整 episode 抽样，每个采集种子块单独重采。最高减最低档始终使用同一次抽样。无可用动作对的种子或任务对保留为空；差值使用高低档共有的观察。区间仅描述两条训练种子与这些轨迹下的变动。不同任务对共用策略和轨迹，正差任务对数用于描述异质性。两种子不足以稳定估计训练随机性。

## 主要结果

| 子集 | 有向对数 | Gap < 0.25 | Gap ≥ 1.5（一致率 %） | 高减低，百分点［95% 区间］ | 2222 / 3535，百分点 | 正差对数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{block(comparison)}

| 子集（一致率 %） | [0, 0.25) | [0.25, 0.5) | [0.5, 1) | [1, 1.5) | ≥1.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
{block(curves)}

按动作对类型检查 Gap 曲线，避免把动作组合构成的变化直接解释为同一种决策中的一致性改善。分层差值仅汇总高低档都可计算的任务对。组间比较还受任务本身和轨迹状态分布影响。既有[动作 regret](../szc-vdn64-action-regret/README.md)用参考 Q 衡量被选动作的价值差，本次所有合法对的方向一致率赋予每个动作对相同权重。

| 动作对类型 | 任务对组 | 高低档都有数据的有向对数 | 高减低，百分点［95% 区间］ |
| --- | --- | ---: | ---: |
{block(family_rows)}

| 子集 | Top-1 一致率 | 去除目标近并列的高减低，百分点 | 去除源精确并列的高减低，百分点 |
| --- | ---: | ---: | ---: |
{block(sensitivity)}

## 专家本任务胜率

| 任务 | 训练种子 | 实际训练步数 | 自身评估胜局/局数 | 胜率 | 运行 ID |
| --- | ---: | ---: | ---: | ---: | --- |
{block(model_rows)}

胜率反映各参考策略的任务能力。胜率较低的策略给出的排序证据应结合其任务能力解读。预先指定的十个模型全部保留。

## 固定轨迹与核验

| 任务 | 轨迹局数 | 胜局 | 有效 Agent 决策 | 采集模型离线 Top-1 与实际动作一致数 |
| --- | ---: | ---: | ---: | ---: |
{block(data_rows)}

轨迹、权重、配置、近并列计数与重放核验见 [audit.json](audit.json)。A–D 的有效决策数与历史分析逐任务相符。逐局表的每一行对应一个有向任务对、训练种子、采集种子、episode 和 Gap 档。逐局 Top-1 分母在同一局的五档重复记录，汇总 Top-1 时每局只计一次。

- [逐有向任务对和种子数据](cross_task_agreement.csv) · [Gap 汇总和敏感性](gap_agreement_by_bin.csv) · [矩阵 CSV](task_agreement_matrix.csv) · [逐局统计](per_episode.csv)
- [一致率矩阵](task_agreement_matrix.png) · [Gap 曲线](gap_agreement.png) · [单位重叠对比](unit_overlap_comparison.png)
- [离线评价](analyze.py) · [汇总脚本](summarize.py)。实际调度计划和轨迹位于远端 `{base}`。
""")

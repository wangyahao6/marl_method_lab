"""Compare source- and target-state Gap curves with paired resampling."""
import argparse
import hashlib
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ts5-cross-task-gap-generalization"))

from analyze import BINS, COUNTS, FAMILIES, SEEDS, TASKS, json_write, read, write_csv
from archive import read_csv, verify
from shutil import copy2
from summarize import boot, group_masks, interval, mean_finite, percentage, rates


GROUPS = {"all": "全部", "overlap": "有共同单位", "disjoint": "无共同单位"}
CONTRAST = "high_minus_low"


def episode_counts(directory, audit, state_distribution):
    """Restore the shared bootstrap's [panel, episode, seed, other, bin, family, metric] layout."""
    counts = np.zeros((5, 128, 2, 5, len(BINS), len(FAMILIES), len(COUNTS)), dtype=np.int64)
    by_panel = {d["task"]: {(ep["seed"], ep["index"]): i
                            for i, ep in enumerate(d["episodes_manifest"])}
                for d in audit["datasets"]}
    seen = set()
    for row in read_csv(directory / "per_episode.csv"):
        panel = row[state_distribution]
        other = row["target" if state_distribution == "source" else "source"]
        if row.get("state_task", panel) != panel or panel == other:
            raise ValueError(f"Episode is assigned to the wrong trajectory task: {row}")
        episode = int(row["rollout_seed"]), int(row["episode"])
        key = (TASKS.index(panel), by_panel[panel][episode], SEEDS.index(int(row["training_seed"])),
               TASKS.index(other), BINS.index(row["gap_bin"]))
        if key in seen:
            raise ValueError(f"Duplicate episode counts: {key}")
        seen.add(key)
        for family, fields in enumerate(FAMILIES):
            prefix = "" if fields == "all" else fields + "_"
            counts[key][family] = [int(row[prefix + name]) for name in COUNTS]
    if len(seen) != 25600:
        raise ValueError("Incomplete episode counts")
    return counts


def ref_summary(directory):
    return {(r["group"], r["seed"], r["gap_bin"]): r
            for r in read_csv(directory / "gap_agreement_by_bin.csv")
            if r["variant"] == "primary" and r["action_family"] == "all"}


def aligned_stats(directory, audit, state_distribution):
    counts = episode_counts(directory, audit, state_distribution)
    # The shared routine uses one bootstrap iteration/seed/episode key per draw.
    bins, differences = boot(counts, audit["datasets"])
    estimates = rates(counts.sum(axis=1))[..., 0]
    if state_distribution == "target":
        bins, differences = bins.swapaxes(1, 2), differences.swapaxes(1, 2)
        estimates = estimates.swapaxes(0, 2)
    return estimates, bins[..., 0], differences[..., 0]


def stats_fields(source, target):
    return dict(source_state_pct_or_pp=source, target_state_pct_or_pp=target,
                source_minus_target_pp=source-target if source is not None and target is not None else None)


def interval_fields(source, target):
    return {key: value for name, values in (
        ("source_state", source), ("target_state", target), ("source_minus_target", source-target))
        for key, value in zip((name + "_ci_low_pp_or_pct", name + "_ci_high_pp_or_pct"), interval(values))}


def comparison_rows(base, old, source, target, masks):
    source_ref, target_ref = ref_summary(base), ref_summary(old)
    _, sb, sd = source
    _, tb, td = target
    rows = []
    for group, mask in masks.items():
        for seed in (*map(str, SEEDS), "mean"):
            for b, label in enumerate((*BINS, CONTRAST)):
                s, t = source_ref[group, seed, label], target_ref[group, seed, label]
                sv = float(s["estimate_pct_or_pp"]) if s["estimate_pct_or_pp"] else None
                tv = float(t["estimate_pct_or_pp"]) if t["estimate_pct_or_pp"] else None
                ci = {}
                if seed == "mean":
                    s_boot = mean_finite((sd if label == CONTRAST else sb[..., b])[:, mask], 1)
                    t_boot = mean_finite((td if label == CONTRAST else tb[..., b])[:, mask], 1)
                    ci = interval_fields(s_boot, t_boot)
                    for ref, samples in ((s, s_boot), (t, t_boot)):
                        expected = tuple(float(ref[key]) for key in ("ci_low_pct_or_pp", "ci_high_pct_or_pp"))
                        if not all(math.isclose(a, b, abs_tol=1e-10) for a, b in zip(expected, interval(samples))):
                            raise ValueError(f"Bootstrap does not reproduce archived interval: {group}/{label}")
                else:
                    ci = {key: None for key in interval_fields(sd[:, 0, 1], td[:, 0, 1])}
                rows.append(dict(group=group, seed=seed, gap_bin=label, **stats_fields(sv, tv), **ci,
                    source_state_supported_task_pairs=s["directed_pairs_with_data"],
                    target_state_supported_task_pairs=t["directed_pairs_with_data"],
                    source_state_positive_task_pairs=s["positive_directed_pairs"],
                    target_state_positive_task_pairs=t["positive_directed_pairs"]))
    return rows


def pair_rows(source, target, overlap):
    sp, _, sb = source
    tp, _, tb = target
    rows = []
    for i, source_task in enumerate(TASKS):
        for j, target_task in enumerate(TASKS):
            if i == j:
                continue
            source_delta = sp[i, :, j, -1] - sp[i, :, j, 0]
            target_delta = tp[i, :, j, -1] - tp[i, :, j, 0]
            empty_ci = {key: None for key in interval_fields(sb[:, i, j], tb[:, i, j])}
            for k, seed in enumerate((*map(str, SEEDS), "mean")):
                if seed == "mean":
                    source_value = mean_finite(source_delta, 0)
                    target_value = mean_finite(target_delta, 0)
                    ci = interval_fields(sb[:, i, j], tb[:, i, j])
                else:
                    source_value, target_value = source_delta[k], target_delta[k]
                    ci = empty_ci
                rows.append(dict(source=source_task, target=target_task, unit_overlap=bool(overlap[i, j]),
                                 seed=seed, **stats_fields(percentage(source_value), percentage(target_value)), **ci))
    return rows


def figure(base, grouped):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(12.7, 4.2), constrained_layout=True)
    names = ("All task pairs", "Shared unit type", "No shared unit type")
    for ax, (group, title) in zip(axes, zip(GROUPS, names)):
        rows = [grouped[group, label] for label in BINS]
        for key, label, color, marker in (("source_state", "Source state", "#8e481a", "o"),
                                           ("target_state", "Target state", "#146589", "s")):
            y = np.array([r[key + "_pct_or_pp"] for r in rows], dtype=float)
            lo = np.array([r[key + "_ci_low_pp_or_pct"] for r in rows], dtype=float)
            hi = np.array([r[key + "_ci_high_pp_or_pct"] for r in rows], dtype=float)
            ax.plot(range(5), y, color=color, marker=marker, linewidth=2, label=label)
            ax.fill_between(range(5), lo, hi, color=color, alpha=0.13)
        ax.set(title=title, xlabel="Normalized source Gap",
               xticks=range(5), xticklabels=("<.25", ".25–.5", ".5–1", "1–1.5", "≥1.5"))
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Pair agreement (%)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.savefig(base / "source_vs_target_state.png", dpi=185)
    plt.close(fig)


def extend_report(base, grouped, pairs):
    table = []
    for group, label in GROUPS.items():
        row = grouped[group, CONTRAST]
        table.append(f"| {label} | {row['source_state_pct_or_pp']:+.2f} | "
                     f"{row['target_state_pct_or_pp']:+.2f} | {row['source_minus_target_pp']:+.2f} "
                     f"[{row['source_minus_target_ci_low_pp_or_pct']:+.2f}, "
                     f"{row['source_minus_target_ci_high_pp_or_pct']:+.2f}] |")
    seed_mean_pairs = [p for p in pairs if p["seed"] == "mean"]
    disjoint = [p for p in seed_mean_pairs if not p["unit_overlap"]]
    positive = sum(p["source_state_pct_or_pp"] > 0 and p["target_state_pct_or_pp"] > 0 for p in disjoint)
    table_text = "\n".join(table)
    comparison = f"""
## 与目标任务状态评价并列比较

20 个有向任务对使用相同的十个模型、两个训练种子和五个固定数据集。A→B 的源状态评价在 A 轨迹上运行两网，目标状态评价在 B 轨迹上运行两网。两者都用 A 策略分箱。源状态的轨迹仍由原 VDN-FT 采集模型产生。

| 子集 | 源状态高减低，百分点 | 目标状态高减低，百分点 | 两差值之差（源减目标），百分点［95% 区间］ |
| --- | ---: | ---: | ---: |
{table_text}

无共同单位类型的 10 个有向任务对中，有 {positive} 对在两种状态分布下都出现正的高减低差值。分布间比较使用同一次训练种子抽样和同一任务的同一次分块 episode 抽样，先对各有向任务对计算高减低，再等权汇总。该差值反映两组固定轨迹上的预测强度差。不同状态下合法动作对、访问频率和 Gap 分箱成员可以变化。两个训练种子的区间只描述本实验条件下的变动。

- [原目标状态报告](../ts5-cross-task-gap-generalization/README.md) · [两种状态汇总 CSV](state_distribution_comparison.csv) · [逐有向对差值](pair_state_comparison.csv) · [五档对比图](source_vs_target_state.png)
"""
    report = base / "README.md"
    text = report.read_text()
    text = text.split("\n## 与目标任务状态评价并列比较\n", 1)[0].rstrip() + "\n"
    for name in ("analyze.py", "summarize.py"):
        text = text.replace(f"]({name})", f"](../ts5-cross-task-gap-generalization/{name})")
    text = text.replace("E 使用同一 2M/阶段 VDN-FT 采集运行的 E 末检查点和同一协议补采。", "E 沿用原目标状态实验按相同协议补采的归档轨迹。")
    text = text.replace("实际调度计划和轨迹位于远端", "本轮只重放已有权重和轨迹。评价调度计划与产物位于远端")
    report.write_text(text + comparison)


def compare(base):
    plan = read(base / "plan.json")
    old = Path(plan["target_state_results"])
    source_audit = read(base / "audit.json")
    target_audit = read(old / "audit.json")
    assert source_audit["state_distribution"] == "source"
    assert source_audit["training_seeds"] == target_audit["training_seeds"]
    for key, fields in (("models", ("task", "seed", "sha256")), ("datasets", ("task", "sha256", "episodes_manifest"))):
        assert [[r[f] for f in fields] for r in source_audit[key]] == [
            [r[f] for f in fields] for r in target_audit[key]], key
    for name in ("gap_agreement_by_bin.csv", "per_episode.csv"):
        assert hashlib.sha256((old/name).read_bytes()).hexdigest() == target_audit["output_sha256"][name]

    verify(base, source_audit)
    masks = group_masks(source_audit["compatible_input"]["task_rosters"])
    source = aligned_stats(base, source_audit, "source")
    target = aligned_stats(old, target_audit, "target")
    rows = comparison_rows(base, old, source, target, masks)
    pairs = pair_rows(source, target, masks["overlap"])
    write_csv(base/"state_distribution_comparison.csv", rows)
    write_csv(base/"pair_state_comparison.csv", pairs)
    grouped = {(r["group"], r["gap_bin"]): r for r in rows if r["seed"] == "mean"}
    figure(base, grouped)
    extend_report(base, grouped, pairs)
    source_audit["comparison"] = dict(
        reference_experiment="ts5-cross-task-gap-generalization",
        reference_audit_sha256=hashlib.sha256((old/"audit.json").read_bytes()).hexdigest(),
        comparison_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        same_weight_and_trajectory_sha256=True, archived_intervals_reproduced=True,
        bootstrap="Same training seed draw and episode draw for each trajectory task in both conditions")
    source_audit["checks"]["csv_counts_and_macro_averages_recomputed"] = True
    source_audit["output_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in base.iterdir() if p.name != "audit.json"
                                     and p.suffix in (".md", ".csv", ".png")}
    json_write(base/"audit.json", source_audit)


def archive(base):
    plan = read(base / "plan.json")
    repo = Path(plan["repo"])
    results = repo / "docs/results"
    report_dir = Path(__file__).resolve().parent
    audit = read(base / "audit.json")
    for name, digest in audit["output_sha256"].items():
        if hashlib.sha256((base/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Output changed before archiving: {name}")
        copy2(base/name, report_dir/name)
    copy2(base/"audit.json", report_dir/"audit.json")
    relative = report_dir.relative_to(results)
    files = {p.stem + ("_plot" if p.suffix == ".png" else ""): str(relative/p.name)
             for p in sorted(report_dir.iterdir()) if p.suffix in (".png", ".csv", ".json", ".py")}
    catalog_path = results/"catalog.json"
    catalog = read(catalog_path)
    entry = dict(id=base.name, category="behavioral-analysis", status="completed",
                 report=str(relative/"README.md"), files=files, training_seeds=list(SEEDS),
                 task_order=list(TASKS),
                 comparison=dict(kind="fixed_history_cross_task_q_ranking", state_distribution="source",
                                 reference_experiment="ts5-cross-task-gap-generalization",
                                 episodes_per_task=128, keys=["source", "target", "seed", "gap_bin"]),
                 interpretation_limits=["Offline ranking agreement conditional on the archived source-task trajectories.",
                                        "Two training seeds. Performance transfer was not evaluated."])
    catalog["experiments"] = [e for e in catalog["experiments"] if e["id"] != base.name] + [entry]
    json_write(catalog_path, catalog)
    index = results/"README.md"
    text = index.read_text()
    if entry["report"] not in text:
        lines = text.splitlines()
        offset = next(i for i,line in enumerate(lines)
                      if "ts5-cross-task-gap-generalization/README.md" in line)
        lines.insert(offset+1, f"| [TS5 · 源任务状态下的 Gap 一致性]({entry['report']}) | 同一组权重与固定轨迹 | 源／目标任务状态并列，核对无共同单位类型的任务对。 |")
        index.write_text("\n".join(lines)+"\n")
    for command in ("build", "check"):
        subprocess.run(["python3","scripts/experiment_index.py",command],cwd=repo,check=True)
    paths = ["docs/results", "docs/environments", "docs/architectures"]
    subprocess.run(["git","add","--",*paths],cwd=repo,check=True)
    subprocess.run(["git","-c","core.whitespace=cr-at-eol","diff","--cached","--check"],cwd=repo,check=True)
    subprocess.run(["git","-c","user.name=Codex","-c","user.email=codex@openai.com","commit",
                    "-m","Archive paired TS5 source- and target-state comparison"],cwd=repo,check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    base = parser.parse_args().base
    compare(base)
    archive(base)

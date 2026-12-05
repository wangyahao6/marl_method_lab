"""Summarize terminal truncated-Softplus runs with both archived TS5 controls."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

from summarize_ts5_cpr_1m import Export, GRADIENTS, finite, statistics


WIN_COLUMNS = tuple(f"{task}_win_pct" for task in "ABCDE")
STAGE_METRICS = ("acc_pct", "bwt_pp", "fwt_pp", "learning_auc_pct", "old_task_win_pct", *WIN_COLUMNS)
DATASETS = ("runs", "stage_metrics", "learning_curves", "evaluations", "independent_final",
            "preference_diagnostics", "gradient_diagnostics", "q_updates")


def end_outcomes(rows):
    outcomes = rows.get("outcomes")
    return sorted((row["seed"], row["index"], row["won"]) for row in outcomes) if outcomes else None


def summarize_run(ex, task, method, tables, issues):
    run = Path(task["run_dir"])
    argv = task["argv"]
    parent = Path(argv[argv.index("--parent") + 1])
    status = ex.read(run / "status.json")
    launcher = ex.read(run / "launcher_status.json")
    restore = ex.read(run / "branch_restore.json")
    launch = ex.read(run / "launch.json")
    ret = ex.read(run / "retention.json")
    stages = ret.get("stages", [])
    ident = dict(run_id=task["id"], seed=task["metadata"]["seed"], method=task["metadata"]["method"],
                 parent_run_id=parent.name, min_gap=0.5, baseline_reused=False)
    complete = (status.get("status") == "completed" and launcher.get("exit_code") == 0
                and [s["phase"] for s in stages] == list(range(5)))
    config_file = f"configs/{task['id']}.json"
    ex.json(config_file, dict(config=ex.read(run / "config.json"), protocol=ex.read(run / "protocol.json"),
                              branch_restore=restore, launch=launch, status=status, launcher_status=launcher))
    tables["runs"].append(dict(
        ident, status=status.get("status", launcher.get("state", "unavailable")),
        exit_code=launcher.get("exit_code"), complete=complete, commit=launch.get("git_commit"),
        completed_global_steps=status.get("t_env"),
        new_training_steps=(status["t_env"] - restore["t_env"] if "t_env" in status and "t_env" in restore else None),
        elapsed_seconds=status.get("elapsed_seconds"), config=config_file,
        restored_model_matches=(restore["model_hash"] == restore["parent_model_hash"]
                                if "model_hash" in restore and "parent_model_hash" in restore else None),
    ))

    def events(path):
        try:
            yield from ex.lines(path)
        except json.JSONDecodeError as error:
            issues.append(dict(path=str(path), error=str(error)))

    evaluations = [row for row in events(parent / "evaluations.jsonl") if row["phase"] == 0]
    evaluations.extend(events(run / "evaluations.jsonl"))
    for row in evaluations:
        keys = ("phase", "task", "label", "t_env", "wins", "episodes", "win_rate")
        tables["evaluations"].append(dict(ident, **{key: row[key] for key in keys}, shared_prefix=row["phase"] == 0))
    for stage in stages:
        phase = stage["phase"]
        points = sorted((row for row in evaluations if row["phase"] == phase and row["task"] == stage["task"]
                         and row["label"] in ("phase_start", "periodic", "stage_end")), key=lambda row: row["t_env"])
        for point in points:
            tables["learning_curves"].append(dict(
                ident, phase=phase, task=stage["task"], t_env=point["t_env"], stage_steps=point["t_env"] - stage["start"],
                label=point["label"], wins=point["wins"], episodes=point["episodes"],
                win_pct=100 * point["wins"] / point["episodes"], shared_prefix=phase == 0,
            ))
        # Use the same focus stage endpoint and regular training points as the archived Hinge comparison.
        area = None
        if points and points[0]["t_env"] == stage["start"] and points[-1]["t_env"] == stage["t_env"]:
            area = 100 * sum((a["wins"] / a["episodes"] + b["wins"] / b["episodes"])
                             * (b["t_env"] - a["t_env"]) / 2 for a, b in zip(points, points[1:]))
            area /= stage["t_env"] - stage["start"]
        rates = stage["win_rates"]
        old_rates = [value for name, value in rates.items() if name != stage["task"]]
        tables["stage_metrics"].append(dict(
            ident, phase=phase, training_task=stage["task"], start=stage["start"], t_env=stage["t_env"],
            shared_prefix=phase == 0, acc_pct=stage.get("acc_percent"), bwt_pp=stage.get("bwt_pp"),
            fwt_pp=stage.get("fwt_pp"), learning_auc_pct=area,
            old_task_win_pct=100 * mean(old_rates) if old_rates else None,
            **{f"{name}_win_pct": value * 100 for name, value in rates.items()},
        ))

    stage_end = {row["task"]: row for row in evaluations if row["phase"] == 4 and row["label"] == "stage_end"}
    for path in sorted((run / "evaluation").glob("*/results.json"), reverse=True):
        if ex.read(path.parent / "launcher_status.json").get("exit_code") != 0:
            continue
        evaluation = ex.read(path)
        for row in evaluation["tasks"]:
            original = stage_end.get(row["task"], {})
            recorded = end_outcomes(row)
            tables["independent_final"].append(dict(
                ident, **{key: row[key] for key in ("task", "wins", "episodes", "win_rate")},
                matches_stage_end=(row["wins"] == original["wins"] and row["episodes"] == original["episodes"]
                                   if original else None),
                matches_stage_end_outcomes=(recorded == end_outcomes(original)
                                            if recorded is not None and end_outcomes(original) is not None else None),
            ))
        break

    preference = defaultdict(lambda: defaultdict(list))
    pair_counts = defaultdict(lambda: defaultdict(int))
    for event in events(run / f"{method}_updates.jsonl"):
        for row in event["historical_tasks"]:
            bucket = preference[event["phase"], row["task"]]
            if "margin_activity" in tables:
                count = row["valid_pairs"]
                for historical_task in (row["task"], "all"):
                    totals = pair_counts[event["phase"], historical_task]
                    totals["valid_pairs"] += count
                    totals["active_pairs"] += count - (row["margin_reached_pairs"] or 0)
                    totals["pair_violations"] += round(count * (row["pair_violation_rate"] or 0))
                    totals["top1_flips"] += row["top1_flips"]
                    totals["top1_states"] += row["top1_states"]
            for field in ("sampled_episodes", "valid_pairs", "pair_violation_rate", "margin_reached_pairs",
                          "margin_reached_rate", "pair_gap_current_mean"):
                if finite(row.get(field)):
                    bucket[field].append(row[field])
    for (phase, historical_task), bucket in preference.items():
        row = dict(ident, phase=phase, historical_task=historical_task)
        for field, values in bucket.items():
            row.update({f"{field}_{stat}": value for stat, value in statistics(values).items()})
        tables["preference_diagnostics"].append(row)

    for (phase, historical_task), counts in pair_counts.items():
        pairs, states = counts["valid_pairs"], counts["top1_states"]
        tables["margin_activity"].append(dict(
            ident, phase=phase, historical_task=historical_task, **counts,
            active_pair_ratio=counts["active_pairs"] / pairs if pairs else None,
            pair_violation_rate=counts["pair_violations"] / pairs if pairs else None,
            top1_flip_rate=counts["top1_flips"] / states if states else None,
        ))

    gradients = defaultdict(list)
    for row in events(run / "experiment_metrics.jsonl"):
        if row.get("context", {}).get("event") == "gradient_monitor" and row.get("metric") in GRADIENTS:
            if finite(row.get("value")):
                gradients[row["phase"], row["metric"]].append(row["value"])
    tables["gradient_diagnostics"].extend(dict(ident, phase=phase, metric=metric, **statistics(values))
                                          for (phase, metric), values in gradients.items())
    tables["q_updates"].extend(dict(ident, **row) for row in events(run / f"{method}_q_updates.jsonl"))


def add_controls(ex, baseline, controls, tables):
    for name in DATASETS:
        path = baseline / f"{name}.csv"
        with path.open("r", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["method"] not in controls:
                    continue
                row.update(seed=int(row["seed"]), baseline_reused=True)
                if row.get("phase") not in (None, ""):
                    row["phase"] = int(row["phase"])
                if name == "runs":
                    ex.json(row["config"], ex.read(baseline / row["config"]))
                elif name == "stage_metrics":
                    old = [float(row[metric]) for metric in WIN_COLUMNS
                           if row.get(metric) and metric != f"{row['training_task']}_win_pct"]
                    row["old_task_win_pct"] = mean(old) if old else None
                tables[name].append(row)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        ex.sources[str(path)] = dict(bytes=path.stat().st_size, sha256=digest.hexdigest())


def paired_deltas(stages, methods):
    controls = {(r["method"], r["seed"], r["parent_run_id"], r["phase"]): r
                for r in stages if r["method"] in methods[:-1]}
    pairs = []
    for row in stages:
        if row["method"] != methods[-1] or row["phase"] == 0:
            continue
        for method in methods[:-1]:
            control = controls.get((method, row["seed"], row["parent_run_id"], row["phase"]))
            pair = {key: row[key] for key in ("run_id", "seed", "parent_run_id", "phase", "training_task")}
            pair.update(method=row["method"], control=method, matched=control is not None,
                        control_run_id=control["run_id"] if control else None)
            for field in STAGE_METRICS:
                pair[f"{field}_delta"] = (float(row[field]) - float(control[field]) if control
                                          and row.get(field) not in (None, "") and control.get(field) not in (None, "")
                                          else None)
            pairs.append(pair)
    return pairs


def plot_curves(path, curves, methods, seeds, phases=range(1, 5)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(phases), figsize=(3.25 * len(phases), 3.4),
                               sharey=True, constrained_layout=True)
    for phase, axis in zip(phases, axes):
        for method, color in zip(methods, ("black", "tab:blue", "tab:orange", "tab:green")):
            for seed, style in zip(seeds, ("-", "--")):
                points = sorted((row for row in curves if (row["phase"], row["method"], row["seed"]) ==
                                 (phase, method, seed)), key=lambda row: int(row["stage_steps"]))
                if points:
                    axis.plot([int(row["stage_steps"]) / 1e6 for row in points], [float(row["win_pct"]) for row in points],
                              style, color=color, label=f"{method}, {seed}")
        axis.set(title=f"Task {'ABCDE'[phase]}", xlabel="Stage steps (millions)", ylim=(0, 100))
    axes[0].set_ylabel("Win rate (%)")
    if axes[-1].lines:
        axes[-1].legend(fontsize=6)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def render(path, summary, tables, paired, methods):
    lines = ["# TS5‑1M · 截断 Softplus 与动态参考", "",
             f"训练完成 {summary['training_complete']}/{summary['new_training_total']} 条，"
             f"独立终点评价完成 {summary['independent_new_points']}/{5 * summary['new_training_total']} 个任务点。", "",
             "截断版在归一化在线 Q 间隔小于 0.5 时保持普通 Softplus 梯度，达到 0.5 后偏好梯度归零。"
             "既有普通 Softplus 与 Hinge‑0.5 共用相同归档 A 前缀，各分支沿用相同的历史采样及胜率门控规则。"
             "后续历史由各自策略采集。", "",
             "| 方法 | E 末种子数 | ACC % | BWT pp | FWT pp | A–D 胜率 % | D AUC % | E AUC % |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    def score(rows, key):
        values = [float(row[key]) for row in rows if row.get(key) not in (None, "")]
        if not values:
            return "N/A"
        return f"{mean(values):.2f}" + (f" ± {stdev(values):.2f}" if len(values) > 1 else "")

    for method in methods:
        stages = [row for row in tables["stage_metrics"] if row["method"] == method]
        end = [row for row in stages if row["phase"] == 4]
        vals = [score(end, column) for column in ("acc_pct", "bwt_pp", "fwt_pp", "old_task_win_pct")]
        vals.extend(score([row for row in stages if row["phase"] == phase], "learning_auc_pct") for phase in (3, 4))
        lines.append(f"| {method} | {len(end)} | " + " | ".join(vals) + " |")
    by_pair = {(row["seed"], row["control"], row["phase"]): row for row in paired}
    if by_pair:
        lines += ["", "| 种子 | 截断版减 | ΔD AUC pp | ΔE AUC pp | ΔA–D 胜率 pp | ΔBWT pp |",
                  "| ---: | --- | ---: | ---: | ---: | ---: |"]
    for seed, control in sorted({(row["seed"], row["control"]) for row in paired}):
        d = by_pair.get((seed, control, 3), {})
        e = by_pair.get((seed, control, 4), {})
        values = [row.get(key) for row, key in ((d, "learning_auc_pct_delta"), (e, "learning_auc_pct_delta"),
                                                (e, "old_task_win_pct_delta"), (e, "bwt_pp_delta"))]
        lines.append(f"| {seed} | {control} | " + " | ".join(
            "N/A" if value is None else f"{value:+.2f}" for value in values) + " |")
    lines += ["", "数值按种子等权汇总，± 为样本标准差。AUC 用阶段开始、周期与阶段末胜率按实际步数积分。"
              "独立终点评价沿用阶段末 focus 种子。两个训练种子仅用于配对描述。", "",
              "[逐阶段指标](stage_metrics.csv) · [逐种子配对差值](paired_by_phase.csv) · "
              "[终点评价复核](independent_final.csv) · [在线偏好诊断](preference_diagnostics.csv) · "
              "[梯度诊断](gradient_diagnostics.csv) · [参考更新](q_updates.csv)", "",
              "![B–E 学习曲线](learning_curves.png)", ""]
    if (path.parent / "pair_gradient_diagnostics.csv").is_file():
        lines += ["[同批历史动作对的三种损失梯度](pair_gradient_diagnostics.csv)", ""]
    if summary["read_issues"]:
        lines += ["部分日志读取到不完整记录。文件与解析错误见 `execution_summary.json`。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def report(plan_path):
    ex = Export(plan_path, plan_path.parent)
    plan = ex.read(plan_path)
    methods = plan["report_methods"]
    tables = {name: [] for name in DATASETS}
    issues = []
    for task in plan["tasks"]:
        if task["type"] == "training":
            summarize_run(ex, task, plan["method"], tables, issues)
    new_runs = list(tables["runs"])
    new_evaluations = list(tables["independent_final"])
    add_controls(ex, Path(plan["existing_results"]), methods[:-1], tables)
    pairs = paired_deltas(tables["stage_metrics"], methods)
    for name, rows in tables.items():
        ex.csv(f"{name}.csv", rows, ("run_id", "seed", "method", "parent_run_id"))
    ex.csv("paired_by_phase.csv", pairs, ("run_id", "seed", "method", "control", "phase", "parent_run_id"))
    summary = dict(training_complete=sum(row["complete"] for row in new_runs), new_training_total=len(new_runs),
                   independent_new_points=len(new_evaluations),
                   independent_matching_points=sum(row.get("matches_stage_end_outcomes") is True for row in new_evaluations),
                   read_issues=issues)
    ex.json("execution_summary.json", summary)
    ex.json("source_manifest.json", dict(sources=ex.sources))
    plot_curves(ex.out / "learning_curves.png", tables["learning_curves"], methods, plan["seeds"])
    render(ex.out / "README.md", summary, tables, pairs, methods)
    print(ex.out / "README.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    report(parser.parse_args().plan.resolve())

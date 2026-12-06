"""Summarize the two new truncation rules and the archived fixed baseline."""

import argparse
from pathlib import Path

from diagnose_igapr_dynamic_margin import CAPPED, DYNAMIC, EXACT, FIXED
from report_cpr_truncated_softplus import (
    DATASETS, Export, add_controls, paired_deltas, plot_curves, summarize_run,
)


def render(ex, summary, tables, pairs, plan):
    exact = plan["report_methods"][-1] == EXACT
    if "report_title" in plan:
        title = plan["report_title"]
        protocol = plan["protocol_summary"]
    elif exact:
        title = "# TS5-1M IGAPR 精确历史差异截断"
        protocol = (
            "复用固定 0.5 和有上限动态截断结果。新增两条续训共享各自种子的归档 A 前缀和偏好池。"
            "精确截断点为入选动作对的归一化参考 Q 差的绝对值，随胜率门控的参考刷新更新。"
            "各组的 min_gap 均为 0.5，入选动作对等权。"
        )
    else:
        title = "# TS5-1M IGAPR 动态截断"
        protocol = (
            "固定基线复用原结果。两组续训复用同种子的完整 A 前缀及偏好记忆，后续建池和参考刷新沿用各自策略。"
            f"动态组使用 0.5 斜率和 0.75 上限，统一目标组取参考差与 {plan['unified_target']:.3f} 的较小值。"
            "所有组的 min_gap 均为 0.5，入选动作对等权。"
        )
    lines = [
        title,
        "",
        f"新增训练完成 {summary['training_complete']}/{summary['new_training_total']} 条，"
        f"独立终点评价完成 {summary['independent_new_points']}/{5 * summary['new_training_total']} 个任务点。",
        "",
        protocol,
        "",
        "| 方法 | 种子 | 最终 ACC % | BWT pp | FWT pp | E 末 A–D 胜率 % | D AUC % | E AUC % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    def fmt(value, signed=False):
        return "N/A" if value in (None, "") else format(float(value), "+.2f" if signed else ".2f")

    stages = {(r["method"], r["seed"], r["phase"]): r for r in tables["stage_metrics"]}
    for method in plan["report_methods"]:
        for seed in plan["seeds"]:
            end = stages.get((method, seed, 4), {})
            values = [end.get(k) for k in ("acc_pct", "bwt_pp", "fwt_pp", "old_task_win_pct")]
            values += [stages.get((method, seed, p), {}).get("learning_auc_pct") for p in (3, 4)]
            lines.append(f"| {method} | {seed} | " + " | ".join(map(fmt, values)) + " |")
    lines += ["", "| 方法 | 对照 | 种子 | ΔA–D 胜率 pp | ΔD AUC pp | ΔE AUC pp |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    by_phase = {(row["method"], row["control"], row["seed"], row["phase"]): row for row in pairs}
    for (method, control, seed, phase), row in by_phase.items():
        if phase != 4:
            continue
        d = by_phase.get((method, control, seed, 3), {})
        values = [row.get("old_task_win_pct_delta"), d.get("learning_auc_pct_delta"), row.get("learning_auc_pct_delta")]
        lines.append(f"| {method} | {control} | {seed} | " + " | ".join(fmt(x, True) for x in values) + " |")
    lines += [
        "",
        "逐种子差值用于描述这两个配对结果。独立评价沿用阶段末 focus 种子与每任务 128 局。",
        "",
        "[逐阶段胜率](stage_metrics.csv) · [配对差值](paired_by_phase.csv) · [独立终点评价](independent_final.csv)"
        " · [在线偏好诊断](preference_diagnostics.csv) · [参考更新](q_updates.csv)",
        "",
        "![学习曲线](learning_curves.png)",
        "",
    ]
    if (ex.out / "margin_audit.csv").is_file():
        lines += ["[同批动作对诊断](margin_audit.csv)", ""]
    (ex.out / "README.md").write_text("\n".join(lines), encoding="utf-8")


def report(plan_path):
    ex = Export(plan_path, plan_path.parent)
    plan = ex.read(plan_path)
    tables = {name: [] for name in DATASETS}
    issues = []
    for task in plan["tasks"]:
        if task["type"] == "training":
            summarize_run(ex, task, plan["method"], tables, issues)
    runs = list(tables["runs"])
    independent = list(tables["independent_final"])
    methods = plan["report_methods"]
    if "report_title" in plan:
        add_controls(ex, Path(plan["existing_results"]), [methods[0]], tables)
        pairs = paired_deltas(tables["stage_metrics"], [methods[0], methods[1]])
        pairs.extend(paired_deltas(tables["stage_metrics"], methods))
    elif methods[-1] == EXACT:
        add_controls(ex, Path(plan["existing_results"]), methods[:-1], tables)
        pairs = paired_deltas(tables["stage_metrics"], methods)
    else:
        add_controls(ex, Path(plan["existing_results"]), [FIXED], tables)
        pairs = paired_deltas(tables["stage_metrics"], [FIXED, CAPPED])
        pairs.extend(paired_deltas(tables["stage_metrics"], methods))
    for name, rows in tables.items():
        ex.csv(f"{name}.csv", rows, ("run_id", "seed", "method", "parent_run_id"))
    ex.csv("paired_by_phase.csv", pairs, ("run_id", "seed", "method", "control", "phase", "parent_run_id"))
    summary = dict(training_complete=sum(r["complete"] for r in runs), new_training_total=len(runs),
                   independent_new_points=len(independent),
                   independent_matching_points=sum(r["matches_stage_end_outcomes"] is True for r in independent),
                   read_issues=issues)
    ex.json("execution_summary.json", summary)
    ex.json("source_manifest.json", dict(sources=ex.sources))
    plot_curves(ex.out / "learning_curves.png", tables["learning_curves"], plan["report_methods"], plan["seeds"])
    render(ex, summary, tables, pairs, plan)
    print(ex.out / "README.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    report(parser.parse_args().plan.resolve())

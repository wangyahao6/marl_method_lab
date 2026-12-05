"""Export phase outcomes and count-weighted preference diagnostics for the fixed-margin sweep."""

import argparse
from pathlib import Path

from report_cpr_truncated_softplus import (
    DATASETS, Export, paired_deltas, plot_curves, summarize_run,
)


def report(plan_path):
    ex = Export(plan_path, plan_path.parent)
    plan = ex.read(plan_path)
    methods = plan["report_methods"]
    tables = {key: [] for key in (*DATASETS, "margin_activity", "shared_reference_memory")}
    issues = []
    for task in plan["tasks"]:
        if task["type"] != "training":
            continue
        summarize_run(ex, task, plan["method"], tables, issues)
        path = Path(task["run_dir"]) / "shared_reference_memory.jsonl"
        tables["shared_reference_memory"].extend(
            dict(run_id=task["id"], seed=task["metadata"]["seed"], phase=row["phase"], **pool)
            for row in ex.lines(path) for pool in row["historical_pools"]
        )
    pairs = []
    for condition in methods[:-1]:
        pairs.extend(paired_deltas(tables["stage_metrics"], [methods[-1], condition]))
    for name, rows in tables.items():
        ex.csv(f"{name}.csv", rows, ("run_id", "seed", "method", "phase"))
    ex.csv("paired_by_phase.csv", pairs, ("run_id", "seed", "method", "control", "phase", "parent_run_id"))
    ex.json("execution_summary.json", dict(
        training_complete=sum(r["complete"] for r in tables["runs"]),
        new_training_total=len(tables["runs"]),
        independent_new_points=len(tables["independent_final"]),
        independent_matching_points=sum(r["matches_stage_end_outcomes"] is True for r in tables["independent_final"]),
        read_issues=issues,
    ))
    ex.json("source_manifest.json", dict(sources=ex.sources))
    plot_curves(ex.out / "learning_curves.png", tables["learning_curves"], methods, plan["seeds"], phases=range(5))
    columns = ("acc_pct", "bwt_pp", "learning_auc_pct", "old_task_win_pct")
    text = [
        "# TS5-1M IGAPR 固定截断点消融",
        "",
        "每个种子的四档在相同 A 前缀下续训 B–E，并读取相同的逐阶段历史轨迹和参考 Q。"
        "参考更新时间沿用归档固定 0.5 基线。各分支使用同一抽样机制，在线训练进度可影响实际抽样批次。",
        "",
        "| 方法 | 种子 | 阶段 | ACC % | BWT pp | AUC % | 旧任务均值 % | 激活对 % | 排序违反 % | Top-1 Flip % |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    diag = {(r["run_id"], r["phase"]): r for r in tables["margin_activity"] if r["historical_task"] == "all"}
    for row in sorted(tables["stage_metrics"], key=lambda r: (r["method"], r["seed"], r["phase"])):
        activity = diag.get((row["run_id"], row["phase"]), {})
        values = [row.get(k) for k in columns]
        for key in ("active_pair_ratio", "pair_violation_rate", "top1_flip_rate"):
            value = activity.get(key)
            values.append(None if value is None else 100 * value)
        text.append(f"| {row['method']} | {row['seed']} | {row['training_task']} | " +
                    " | ".join("N/A" if v is None else f"{v:.2f}" for v in values) + " |")
    text += [
        "",
        "激活对比例使用当前有符号间隔低于截断点的入选对数除以全部入选对数。"
        "排序违反使用当前有符号间隔小于或等于零。Top-1 Flip 使用相对参考 Top-1 的变化数除以可比较决策数。"
        "比例按阶段内记录的计数汇总，重放时重复抽到的动作对和决策重复计数。A 阶段无历史偏好约束。",
        "",
        "[终态汇总](execution_summary.json) · [分阶段指标](stage_metrics.csv) · "
        "[配对差异](paired_by_phase.csv) · [在线动作诊断](margin_activity.csv) · "
        "[共享历史输入](shared_reference_memory.csv) · [独立终点评价](independent_final.csv) · "
        "[学习曲线数据](learning_curves.csv)",
        "",
        "![阶段学习曲线](learning_curves.png)",
        "",
    ]
    (ex.out / "README.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    report(parser.parse_args().plan.resolve())

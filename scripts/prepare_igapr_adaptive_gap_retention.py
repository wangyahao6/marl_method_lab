"""Plan the paired TS5-1M adaptive gap retention continuation runs."""

from diagnose_igapr_dynamic_margin import BASELINE, FIXED, read_json
from prepare_igapr_dynamic_margin import BASE_PROTOCOL, MAIN, ROOT, write_json


BATCH = "ts5_igapr_adaptive_gap_retention_20261206"
CAPPED = "Adaptive Gap Retention capped"
UNCAPPED = "Adaptive Gap Retention uncapped"
VARIANTS = (
    ("capped", CAPPED, dict(margin_cap=0.5)),
    ("uncapped", UNCAPPED, {}),
)


def prepare():
    baseline = read_json(BASELINE)
    out = MAIN / "results" / BATCH
    out.mkdir(exist_ok=True)
    plan_path = out / "plan.json"
    method = baseline["method"]
    group = dict(experiment_group_id=BATCH, experiment_group_title="TS5-1M IGAPR adaptive gap retention", results=str(out))
    python = str(ROOT / ".venv/bin/python")
    tasks = []
    for key, title, cap in VARIANTS:
        protocol = read_json(ROOT / BASE_PROTOCOL)
        protocol["id"] = f"ts5_igapr_adaptive_gap_retention_{key}"
        protocol[method].pop("margin")
        protocol[method].update(margin_mode="proportional", margin_ratio=0.5, **cap)
        config_path = BASE_PROTOCOL.with_name(f"adaptive_gap_retention_{key}_archived_prefix.json")
        write_json(ROOT / config_path, protocol)
        for source in baseline["tasks"]:
            if source["type"] != "training":
                continue
            seed = source["metadata"]["seed"]
            parent = baseline["prefix_runs"][str(seed)]
            run_id = f"{BATCH}_{key}_seed{seed}_attempt001"
            run = ROOT / "runs" / run_id
            metadata = dict(group, seed=seed, method=title, min_gap=0.5, margin_ratio=0.5, **cap,
                            prefix_id=source["metadata"]["prefix_id"], attempt=1,
                            branch_id=f"{key}_seed{seed}", branch_title=f"{title} seed {seed}")
            tasks.append(dict(id=run_id, type="training", cwd=str(ROOT), run_dir=str(run),
                              queue=BATCH, queue_limit=6, dependencies=[], resources=source["resources"], metadata=metadata,
                              argv=[python, "scripts/run.py", "--suite", "vdn_action_set", "--algorithm", "vdn_1ff",
                                    "--method", method, "--seed", str(seed), "--protocol", str(config_path),
                                    "--run-id", run_id, "--preference-role", "shared-branch", "--parent", parent]))
            tasks.append(dict(id=f"{run_id}_independent_final", type="evaluation", cwd=str(ROOT), queue=BATCH,
                              queue_limit=6, dependencies=[run_id], resources=dict(gpu_mib=0, ram_mib=2500),
                              metadata=metadata, argv=[python, "scripts/evaluate.py", "--run", str(run), "--episodes", "128"]))
    tasks.append(dict(id=f"{BATCH}_report", type="summary", cwd=str(ROOT), queue=BATCH, queue_limit=6,
                      dependencies=[t["id"] for t in tasks], dependency_mode="terminal",
                      resources=dict(gpu_mib=0, ram_mib=3000), metadata=group,
                      argv=[python, "scripts/report_igapr_dynamic_margin.py", str(plan_path)]))
    write_json(plan_path, dict(
        id=BATCH, tasks=tasks, seeds=baseline["seeds"], method=method, nominal_new_training_steps=16_000_000,
        own_policy_history=True, prefix_runs=baseline["prefix_runs"], existing_results=str(BASELINE.parent),
        report_methods=[FIXED, CAPPED, UNCAPPED], report_title="# TS5-1M IGAPR Adaptive Gap Retention",
        protocol_summary="无上限组取 m=0.5r，有上限组取 m=min(0.5r,0.5)。各组共享同种子的归档 A 前缀，"
                         "B–E 保留各自策略建池及严格胜率门控参考刷新。动作对筛选 min_gap=0.5，入选对等权。",
    ))
    print(plan_path)


if __name__ == "__main__":
    prepare()

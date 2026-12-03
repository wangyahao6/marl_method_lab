"""Build the four continuation runs, their independent evaluations, and the summary jobs."""

import json
from pathlib import Path

from diagnose_igapr_dynamic_margin import BASELINE, CAPPED, DYNAMIC, FIXED, LINEAR, read_json


ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parent / "marl_method_lab"
BATCH = "ts5_igapr_dynamic_margin_20261203"
BASE_PROTOCOL = Path("configs/continual/action_preference/ts5/cpr_simple_truncated_softplus/m05_archived_prefix.json")


def write_json(path, value):
    contents = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text() == contents:
        return
    with path.open("x") as stream:
        stream.write(contents)


def prepare():
    baseline = read_json(BASELINE)
    method = baseline["method"]
    out = MAIN / "results" / BATCH
    calibration = read_json(out / "margin_calibration.json")
    target = calibration["target"]
    plan_path = out / "plan.json"
    group = dict(experiment_group_id=BATCH, experiment_group_title="TS5-1M IGAPR dynamic margin",
                 results=str(out))
    plan = dict(id=BATCH, tasks=[], seeds=baseline["seeds"], method=method,
                own_policy_history=True, nominal_new_training_steps=16_000_000,
                prefix_runs=baseline["prefix_runs"], existing_results=str(BASELINE.parent),
                report_methods=[FIXED, CAPPED, DYNAMIC], unified_target=target)
    tasks = plan["tasks"]
    python = str(ROOT / ".venv/bin/python")
    controls = (
        ("dynamic", DYNAMIC, LINEAR),
        ("unified", CAPPED, dict(margin=target, margin_mode="capped")),
    )
    for key, title, updates in controls:
        protocol = read_json(ROOT / BASE_PROTOCOL)
        protocol["id"] = f"ts5_igapr_{key}_margin"
        protocol[method].update(updates)
        protocol_path = BASE_PROTOCOL.with_name(f"{key}_margin_archived_prefix.json")
        write_json(ROOT / protocol_path, protocol)
        for seed in plan["seeds"]:
            for source in baseline["tasks"]:
                if source["type"] not in ("training", "evaluation") or source["metadata"]["seed"] != seed:
                    continue
                prefix = Path(plan["prefix_runs"][str(seed)])
                run_id = f"{BATCH}_{key}_seed{seed}_attempt001"
                run = ROOT / "runs" / run_id
                metadata = dict(group, seed=seed, method=title, min_gap=0.5, margin=protocol[method]["margin"],
                                margin_mode=updates["margin_mode"], attempt=1, prefix_id=prefix.name,
                                branch_id=f"{key}_seed{seed}", branch_title=f"{title} seed {seed}")
                if "margin_cap" in updates:
                    metadata["margin_cap"] = updates["margin_cap"]
                task = dict(source, cwd=str(ROOT), queue=BATCH, metadata=metadata)
                if task["type"] == "training":
                    task.update(id=run_id, run_dir=str(run), dependencies=[],
                                argv=[python, "scripts/run.py", "--suite", "vdn_action_set", "--algorithm", "vdn_1ff",
                                      "--method", method, "--seed", str(seed), "--protocol", str(protocol_path),
                                      "--run-id", run_id, "--preference-role", "shared-branch", "--parent", str(prefix)])
                else:
                    task.update(id=f"{run_id}_independent_final", dependencies=[run_id],
                                argv=[python, "scripts/evaluate.py", "--run", str(run), "--episodes", "128"])
                tasks.append(task)
    train_ids = [task["id"] for task in tasks if task["type"] == "training"]
    for name, argv, dependencies in (
        ("audit", ["scripts/diagnose_igapr_dynamic_margin.py", "audit", str(plan_path)], train_ids),
        ("report", ["scripts/report_igapr_dynamic_margin.py", str(plan_path)], [t["id"] for t in tasks] + [f"{BATCH}_audit"]),
    ):
        tasks.append(dict(id=f"{BATCH}_{name}", type="summary", cwd=str(ROOT), queue=BATCH, queue_limit=6,
                          dependencies=dependencies, dependency_mode="terminal",
                          resources=dict(gpu_mib=0, ram_mib=3000), metadata=group, argv=[python, *argv]))
    write_json(plan_path, plan)
    print(plan_path)


if __name__ == "__main__":
    prepare()

"""Schedule the exact reference-gap TS5-1M continuation and evaluations."""

from pathlib import Path

from diagnose_igapr_dynamic_margin import DYNAMIC, EXACT, FIXED, read_json
from prepare_igapr_dynamic_margin import BATCH as DYNAMIC_BATCH, MAIN, ROOT, BASE_PROTOCOL, write_json


BATCH = "ts5_igapr_exact_reference_gap_20261204"
PROTOCOL = BASE_PROTOCOL.with_name("exact_reference_gap_archived_prefix.json")


def prepare():
    existing = MAIN / "results" / DYNAMIC_BATCH
    previous = read_json(existing / "plan.json")
    out = MAIN / "results" / BATCH
    out.mkdir(exist_ok=True)
    plan_path = out / "plan.json"
    group = dict(experiment_group_id=BATCH, experiment_group_title="TS5-1M IGAPR exact reference-gap margin",
                 results=str(out))
    python = str(ROOT / ".venv/bin/python")
    tasks = []
    train_ids = []
    for source in previous["tasks"]:
        if source["type"] != "training" or source["metadata"]["method"] != DYNAMIC:
            continue
        seed = source["metadata"]["seed"]
        parent = Path(previous["prefix_runs"][str(seed)])
        run_id = f"{BATCH}_seed{seed}_attempt001"
        run = ROOT / "runs" / run_id
        meta = dict(group, seed=seed, method=EXACT, min_gap=0.5, margin_mode="exact_reference_gap",
                    attempt=1, prefix_id=parent.name, branch_id=f"exact_seed{seed}", branch_title=f"{EXACT} seed {seed}")
        tasks.append(dict(id=run_id, type="training", cwd=str(ROOT), run_dir=str(run),
                          queue=BATCH, queue_limit=6, dependencies=[], resources=source["resources"], metadata=meta,
                          argv=[python, "scripts/run.py", "--suite", "vdn_action_set", "--algorithm", "vdn_1ff",
                                "--method", previous["method"], "--seed", str(seed), "--protocol", str(PROTOCOL),
                                "--run-id", run_id, "--preference-role", "shared-branch", "--parent", str(parent)]))
        train_ids.append(run_id)
        tasks.append(dict(id=f"{run_id}_independent_final", type="evaluation", cwd=str(ROOT),
                          queue=BATCH, queue_limit=6, dependencies=[run_id],
                          resources=dict(gpu_mib=0, ram_mib=2500), metadata=meta,
                          argv=[python, "scripts/evaluate.py", "--run", str(run), "--episodes", "128"]))
    audit_id = f"{BATCH}_audit"
    for task_id, command, dependencies in (
        (audit_id, ["scripts/diagnose_igapr_dynamic_margin.py", "audit"], train_ids),
        (f"{BATCH}_report", ["scripts/report_igapr_dynamic_margin.py"], [task["id"] for task in tasks] + [audit_id]),
    ):
        tasks.append(dict(id=task_id, type="summary", cwd=str(ROOT), queue=BATCH, queue_limit=6,
                          dependencies=dependencies, dependency_mode="terminal",
                          resources=dict(gpu_mib=0, ram_mib=3000), metadata=group,
                          argv=[python, *command, str(plan_path)]))
    write_json(plan_path, dict(id=BATCH, tasks=tasks, seeds=previous["seeds"], method=previous["method"],
                               own_policy_history=True, nominal_new_training_steps=8_000_000,
                               prefix_runs=previous["prefix_runs"], existing_results=str(existing),
                               report_methods=[FIXED, DYNAMIC, EXACT]))
    print(plan_path)


if __name__ == "__main__":
    prepare()

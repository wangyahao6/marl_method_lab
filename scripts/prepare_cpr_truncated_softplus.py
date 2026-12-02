"""Prepare the authorized TS5-1M truncation plan for the Ubuntu scheduler."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parent / "marl_method_lab"
BATCH = "ts5_cpr_truncated_softplus_20261202"
METHOD = "tkpr_cpr_simple_truncated_softplus"
TITLE = "Truncated Softplus-0.5"
SEEDS = (2222, 3535)
PROTOCOL = "configs/continual/action_preference/ts5/cpr_simple_truncated_softplus/m05_archived_prefix.json"


def prepare():
    out = MAIN / "results" / BATCH
    plan_path = out / "plan.json"
    python = str(ROOT / ".venv/bin/python")
    tasks = []
    prefix_runs = {}
    group = dict(experiment_group_id=BATCH, experiment_group_title="TS5-1M CPR-Simple Softplus truncation",
                 results=str(out))
    for seed in SEEDS:
        parent = MAIN / "runs" / "tc_coverage" / f"ts5_tc_coverage_20261123_reference_seed{seed}"
        prefix_runs[str(seed)] = str(parent)
        run_id = f"{BATCH}_m05_seed{seed}_attempt001"
        run = ROOT / "runs" / run_id
        metadata = dict(group, seed=seed, method=TITLE, margin=0.5, min_gap=0.5, attempt=1,
                        prefix_id=parent.name, branch_id=f"m05_seed{seed}",
                        branch_title=f"{TITLE} seed {seed}")
        tasks.append(dict(
            id=run_id, type="training", cwd=str(ROOT), run_dir=str(run), queue=BATCH, queue_limit=6,
            dependencies=[], resources=dict(gpu=0, gpu_mib=2000, ram_mib=7500), metadata=metadata,
            argv=[python, "scripts/run.py", "--suite", "vdn_action_set", "--algorithm", "vdn_1ff",
                  "--method", METHOD, "--seed", str(seed), "--protocol", PROTOCOL, "--run-id", run_id,
                  "--preference-role", "shared-branch", "--parent", str(parent)],
        ))
        tasks.append(dict(
            id=f"{run_id}_independent_final", type="evaluation", cwd=str(ROOT),
            queue=BATCH, queue_limit=6, dependencies=[run_id],
            resources=dict(gpu_mib=0, ram_mib=2500), metadata=metadata,
            argv=[python, "scripts/evaluate.py", "--run", str(run), "--episodes", "128"],
        ))
    training_ids = [task["id"] for task in tasks if task["type"] == "training"]
    tasks.append(dict(
        id=f"{BATCH}_gradient_diagnostic", type="summary", cwd=str(ROOT), queue=BATCH, queue_limit=6,
        dependencies=training_ids, dependency_mode="terminal", resources=dict(gpu_mib=0, ram_mib=3000),
        metadata=group, argv=[python, "scripts/diagnose_cpr_truncation.py", str(plan_path)],
    ))
    tasks.append(dict(
        id=f"{BATCH}_report", type="summary", cwd=str(ROOT), queue=BATCH, queue_limit=6,
        dependencies=[task["id"] for task in tasks], dependency_mode="terminal",
        resources=dict(gpu_mib=0, ram_mib=3000), metadata=group,
        argv=[python, "scripts/report_cpr_truncated_softplus.py", str(plan_path)],
    ))
    existing_results = ROOT.parent / "marl_method_lab_cpr_hinge" / "docs/results/parameter-ablations/ts5-cpr-simple-hinge"
    plan = dict(id=BATCH, tasks=tasks, seeds=list(SEEDS), method=METHOD,
                own_policy_history=True, nominal_new_training_steps=8_000_000,
                prefix_runs=prefix_runs, existing_results=str(existing_results),
                report_methods=["TKPR-CPR-Simple", "Hinge-0.5", TITLE])
    out.mkdir(parents=True, exist_ok=True)
    contents = json.dumps(plan, ensure_ascii=False, indent=2) + "\n"
    if plan_path.exists():
        if plan_path.read_text() != contents:
            raise FileExistsError(f"Existing plan differs: {plan_path}")
    else:
        with plan_path.open("x") as handle:
            handle.write(contents)
    print(plan_path)


if __name__ == "__main__":
    prepare()

"""Build a common TS5 history schedule and the four fixed-cutoff paired groups."""

import json
from pathlib import Path

import torch as th

from diagnose_cpr_truncation import agent_path, load_checkpoint, make_mac, read_json, success_path
from drivers.continual.memory import History
from drivers.continual.memory.cpr_simple import initialize_pool, update_pool
from drivers.continual.memory.fixed_reference import file_sha256


ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parent / "marl_method_lab"
BASELINE = MAIN / "results/ts5_cpr_truncated_softplus_20261202/plan.json"
BATCH = "ts5_igapr_fixed_margin_sweep_20261205"
OUT = MAIN / "results" / BATCH
BASE_PROTOCOL = Path("configs/continual/action_preference/ts5/cpr_simple_truncated_softplus/m05_archived_prefix.json")
MARGINS = (0.0, 0.25, 0.375, 0.5)


def write_json(path, value):
    content = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    if path.exists() and path.read_text() == content:
        return
    with path.open("x") as stream:
        stream.write(content)


def prepare_history(seed, run, prefix, method):
    folder = OUT / "shared_history" / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "history.json"
    if manifest_path.exists():
        return manifest_path
    stages = {row["phase"]: row for row in read_json(run / "retention.json")["stages"]}
    events = [json.loads(line) for line in (run / f"{method}_q_updates.jsonl").read_text().splitlines()]
    accepted = {(e["pool_phase"], e["phase"]): e for e in events if e["gate_passed"] and e["phase"] < 4}
    mac, scheme, groups = make_mac(prefix)
    phase_inputs = {phase: [] for phase in range(1, 5)}
    for pool_phase in range(4):
        latest = History.load(success_path(run, pool_phase))
        source = success_path(prefix, 0) if pool_phase == 0 else success_path(run, pool_phase)
        pool = History.load(source)
        if pool_phase:
            initial = stages[pool_phase]["win_rates"][pool["task"]]
            # The final archive retains initial Q beside last-active Q.
            for ep in pool["episodes"]:
                ep["data"]["old_q_values"].copy_(ep["original_q_values"])
                ep["reference_q_phase"] = pool_phase
            pool.update(reference_q_phase=pool_phase, reference_q_checkpoint=pool["reference_checkpoint"],
                        best_win_rate=initial, q_update_count=0)
        initialize_pool(pool, stages[pool_phase]["win_rates"][pool["task"]])
        origin = "archived_prefix" if pool_phase == 0 else "archived_original_q"
        for ref_phase in range(pool_phase, 4):
            event = accepted.get((pool_phase, ref_phase))
            if event:
                if latest.get("reference_q_phase") == ref_phase:
                    pool = latest
                    origin = "archived_active_q"
                else:
                    load_checkpoint(mac, agent_path(run, stages[ref_phase]))
                    update_pool(mac, pool, scheme, groups, ref_phase, event["current_win_rate"],
                                event["reference_q_checkpoint"])
                    origin = "cpu_checkpoint_reconstruction"
            if ref_phase == pool_phase or event:
                path = folder / f"pool{pool_phase}_ref{ref_phase}.th"
                History.save(path, pool)
                entry = dict(pool_phase=pool_phase, reference_phase=ref_phase, task=pool["task"],
                             episodes=len(pool["episodes"]), pool=str(path), sha256=file_sha256(path),
                             source_kind=origin)
            phase_inputs[ref_phase + 1].append(entry)
    write_json(manifest_path, dict(seed=seed, source_run=str(run), prefix=str(prefix), phases=phase_inputs))
    return manifest_path


def prepare():
    th.set_num_threads(1)
    previous = read_json(BASELINE)
    method = previous["method"]
    OUT.mkdir(exist_ok=True)
    plan_path = OUT / "plan.json"
    group = dict(experiment_group_id=BATCH, experiment_group_title="TS5-1M IGAPR fixed margin sweep",
                 results=str(OUT))
    python = str(ROOT / ".venv/bin/python")
    tasks = []
    schedules = {}
    names = [f"Fixed m={margin:g}" for margin in MARGINS]
    for source in previous["tasks"]:
        if source["type"] != "training":
            continue
        seed = source["metadata"]["seed"]
        parent = Path(previous["prefix_runs"][str(seed)])
        schedule = prepare_history(seed, Path(source["run_dir"]), parent, method)
        schedules[str(seed)] = str(schedule)
        for margin, title in zip(MARGINS, names):
            key = f"m{int(margin * 1000):03d}"
            protocol = read_json(ROOT / BASE_PROTOCOL)
            protocol["id"] = f"ts5_igapr_fixed_{key}_shared_history"
            protocol["shared_reference_schedule"] = str(schedule)
            protocol[method]["margin"] = margin
            protocol_path = OUT / "protocols" / f"{key}_seed{seed}.json"
            protocol_path.parent.mkdir(exist_ok=True)
            write_json(protocol_path, protocol)
            run_id = f"{BATCH}_{key}_seed{seed}_attempt001"
            run = ROOT / "runs" / run_id
            meta = dict(group, seed=seed, method=title, min_gap=0.5, margin=margin,
                        attempt=1, prefix_id=parent.name, branch_id=f"{key}_seed{seed}", branch_title=f"{title} seed {seed}")
            tasks.append(dict(id=run_id, type="training", cwd=str(ROOT), run_dir=str(run),
                              queue=BATCH, queue_limit=6, dependencies=[], resources=source["resources"], metadata=meta,
                              argv=[python, "scripts/run.py", "--suite", "vdn_action_set", "--algorithm", "vdn_1ff",
                                    "--method", method, "--seed", str(seed), "--protocol", str(protocol_path),
                                    "--run-id", run_id, "--preference-role", "shared-branch", "--parent", str(parent)]))
            tasks.append(dict(id=f"{run_id}_independent_final", type="evaluation", cwd=str(ROOT),
                              queue=BATCH, queue_limit=6, dependencies=[run_id],
                              resources=dict(gpu_mib=0, ram_mib=2500), metadata=meta,
                              argv=[python, "scripts/evaluate.py", "--run", str(run), "--episodes", "128"]))
    tasks.append(dict(id=f"{BATCH}_report", type="summary", cwd=str(ROOT), queue=BATCH, queue_limit=6,
                      dependencies=[t["id"] for t in tasks], dependency_mode="terminal",
                      resources=dict(gpu_mib=0, ram_mib=3000), metadata=group,
                      argv=[python, "scripts/report_igapr_fixed_margin_sweep.py", str(plan_path)]))
    write_json(plan_path, dict(id=BATCH, tasks=tasks, seeds=previous["seeds"], method=method,
                               nominal_new_training_steps=32_000_000, prefix_runs=previous["prefix_runs"],
                               shared_reference_schedules=schedules, report_methods=names))
    print(plan_path)


if __name__ == "__main__":
    prepare()

"""Submit the six new TS5-1M branches against two verified archived K1 controls."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "drivers/continual"))
from action_set_protocol import matching_shared_protocol

MODES = {"power05": ("TKPR-K1-W-Power-0.5", 0.5),
         "power2": ("TKPR-K1-W-Power-2", 2.0),
         "lambda067": ("TKPR-K1-Lambda-0.67", None)}
SOURCE = "ts5_tkpr_cpr_1m_20261124"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def prepare(out, source):
    jobs, runs = [], []
    linear_by_seed = {r["seed"]: Path(r["path"]) for r in read(
        source.parent / "results/ts5_k1w_weight_ablation_20261129/runs.json")
        if r["variant"] == "linear"}
    for seed in (2222, 3535):
        parent = (source / f"{SOURCE}_A_seed{seed}_attempt001").resolve(strict=True)
        control = (source / f"{SOURCE}_tkpr_k1_seed{seed}_attempt001").resolve(strict=True)
        prefix = read(parent / "protocol.json")
        k1 = read(control / "protocol.json")
        restore = read(control / "branch_restore.json")
        if not (
            Path(restore["parent"]).resolve() == parent
            and restore["model_hash"] == restore["parent_model_hash"]
            and restore["parent_memory_input_hash"] == restore["branch_memory_input_hash"]
            and read(control / "status.json")["status"] == "completed"
            and read(control / "launcher_status.json")["exit_code"] == 0
            and prefix["algorithm"] == "vdn_1ff" and prefix["full_shared_prefix"]
            and prefix["replay_on_switch"] == "ft"
            and prefix["topk_preference"] == k1["topk_preference"]
        ):
            raise ValueError(f"Archive does not match its parent and TS5-1M protocol: {control}")
        linear = linear_by_seed[seed]
        w = read(linear / "protocol.json")
        w_restore = read(linear / "branch_restore.json")
        if not (read(linear / "status.json")["status"] == "completed"
                and read(linear / "launcher_status.json")["exit_code"] == 0
                and matching_shared_protocol(w, prefix)
                and w["topk_preference_weighted"] == k1["topk_preference"]
                and w["k1_state_weighting"] == "linear"
                and Path(w_restore["parent"]).resolve() == parent
                and w_restore["model_hash"] == restore["parent_model_hash"]
                and w_restore["branch_memory_input_hash"] == restore["parent_memory_input_hash"]):
            raise ValueError(f"Linear control does not match the shared prefix: {linear}")
        for mode, (label, alpha) in MODES.items():
            method = "topk_preference_weighted" if alpha is not None else "topk_preference"
            weight = 1.0 if alpha is not None else 0.67
            rid = f"{out.name}_{mode}_seed{seed}_attempt001"
            protocol = f"configs/continual/action_preference/ts5/cpr_shared_1m/k1w_{mode}.json"
            argv = [sys.executable, "scripts/run.py", "--suite", "vdn_action_set",
                    "--algorithm", "vdn_1ff", "--method", method,
                    "--seed", str(seed), "--run-id", rid, "--protocol", protocol,
                    "--preference-role", "shared-branch", "--parent", str(parent)]
            preview = json.loads(subprocess.check_output([*argv, "--dry-run"], cwd=ROOT, text=True))
            effective = preview["details"]["protocol"]
            if not (
                matching_shared_protocol(prefix, effective)
                and [(s["task"], s["steps"]) for s in effective["stages"]]
                == [(task, 1000000) for task in "ABCDE"]
                and effective[method] == dict(k1["topk_preference"], weight=weight)
                and effective.get("k1_gap_power") == alpha
                and effective["k1_state_weighting"] == ("power" if alpha is not None else "uniform")
                and preview["details"]["steps"] == 4000000
            ):
                raise ValueError(f"Unexpected protocol change: {rid}")
            run_dir = preview["output"]
            runs.append(dict(variant=mode, seed=seed, run_id=rid, path=run_dir,
                             parent=str(parent), control=str(control), linear=str(linear)))
            jobs.append(dict(id=rid, cwd=str(ROOT), type="training", dependencies=[], argv=argv,
                             run_dir=run_dir, queue_limit=4,
                             resources=dict(gpu=0, gpu_mib=2000, ram_mib=7500),
                             metadata=dict(seed=seed, branch_id=f"{mode}_seed{seed}", attempt=1,
                                           role="shared-branch", method=label,
                                           prefix_id=parent.name, results=str(out))))
    report = Path(__file__).with_name("report.py").resolve()
    common = dict(cwd=str(ROOT), type="summary", resources=dict(ram_mib=4200),
                  metadata=dict(results=str(out)))
    argv = [sys.executable, str(report), str(out / "plan.json")]
    jobs.append(dict(common, id=out.name + "_archived_controls", dependencies=[],
                     argv=[*argv, "--prepare-controls"]))
    jobs.append(dict(common, id=out.name + "_report", dependencies=[j["id"] for j in jobs],
                     dependency_mode="terminal", argv=argv))
    out.mkdir(parents=True)
    write(out / "runs.json", runs)
    write(out / "plan.json", dict(id=out.name, tasks=jobs,
          metadata=dict(experiment_group_id=out.name,
                        experiment_group_title="TS5-1M TKPR-K1-W parameter ablation")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.out.resolve(), args.runs.resolve())

"""Fixed-history, checkpoint-to-checkpoint greedy action comparison for TS5-1M."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import sys
from types import SimpleNamespace

import numpy as np

TASKS = "ABCDE"
METHODS = {"igapr_all_pairs": "IGAPR all eligible pairs",
           "igapr_single_pair": "IGAPR single pair", "gac_vdn": "GAC-VDN"}
CONTEXT = ("obs", "actions_onehot", "avail_actions", "terminated", "filled", "actions")
INPUT_KEYS = ("agent", "agent_output_type", "mac", "rnn_hidden_dim", "n_agents",
              "n_actions", "obs_last_action", "obs_agent_id", "action_selector")


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_write(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_run(path):
    return (read(path / "config.json"), read(path / "env_info.json"),
            read(path / "protocol.json"), read(path / "retention.json")["stages"])


def checkpoint(run, stage):
    owner = run / stage["checkpoint"] / "agent.th"
    return owner.resolve(strict=True)


def signature(config, info, protocol):
    env = {key: val for key, val in config["env_args"].items() if key != "seed"}
    return dict(model={k:config[k] for k in INPUT_KEYS}, env=env, layout=info["action_layout"],
                task_rosters=protocol["tasks"], evaluation=protocol["evaluation"],
                game_version=protocol["sc2_game_version"])


def initialize(repo, collector):
    os.environ["MARL_PROTOCOL"] = str(collector / "protocol.json")
    sys.path[:0] = [str(repo / path) for path in ("drivers/continual", "src", "vendor/smacv2", ".")]
    import torch
    import action_set_train as driver
    import learners.action_set_preference as pref
    torch.set_num_threads(1)
    return torch, driver, pref


def evaluated_outcomes(run, phase, task, t_env):
    with (run / "evaluations.jsonl").open() as stream:
        for line in stream:
            data = json.loads(line)
            if (data["label"], data["phase"], data["task"], data["t_env"]) == ("stage_end", phase, task, t_env):
                return data["outcomes"]
    raise ValueError(f"Missing archived evaluation for {run}/{task}")


def collect(plan, output, task):
    repo, source = Path(plan["repo"]), Path(plan["collector"])
    th, driver, _ = initialize(repo, source)
    config, info, protocol, stages = load_run(source)
    phase = TASKS.index(task)
    stage = stages[phase]
    point = checkpoint(source, stage)
    state = th.load(point, map_location="cpu")
    settings = driver.evaluation_settings(protocol, task, focus=True)
    spec = driver.episode_spec(info)
    archived = evaluated_outcomes(source, phase, task, stage["t_env"])
    traces, observed = [], []
    with driver.isolated_rollouts():
        for seed in settings["seeds"]:
            with driver.greedy_runner(SimpleNamespace(**config), spec, info["action_layout"], state, task, seed) as runner:
                for index in range(settings["episodes_per_seed"]):
                    batch = runner.run(test_mode=True)
                    won = bool(runner.last_episode_info.get("battle_won", False))
                    event = dict(seed=seed, index=index, length=runner.t, won=won)
                    observed.append(event)
                    traces.append(dict(event, data={key: batch[key][0, :runner.t+1].cpu().clone()
                                                     for key in CONTEXT}))
    observed_by_key = {(r["seed"], r["index"]):(r["length"],r["won"]) for r in observed}
    archived_by_key = {(r["seed"], r["index"]):(r["length"],r["won"]) for r in archived}
    assert len(observed_by_key) == len(archived_by_key) == 128
    archive = output / f"history_{task}.th"
    temp = archive.with_suffix(".tmp")
    th.save(traces, temp)
    temp.replace(archive)
    write(output / f"history_{task}.json", dict(task=task, source_run=source.name, collector_checkpoint=str(point),
          collector_checkpoint_sha256=sha(point), t_env=stage["t_env"], settings=settings,
          episodes=len(traces), wins=sum(r["won"] for r in observed), sha256=sha(archive),
          archived_win_matches=sum(observed_by_key[k][1] == archived_by_key[k][1] for k in observed_by_key),
          archived_length_matches=sum(observed_by_key[k][0] == archived_by_key[k][0] for k in observed_by_key),
          episodes_manifest=observed))


def score(plan, output):
    repo, source = Path(plan["repo"]), Path(plan["collector"])
    th, driver, pref = initialize(repo, source)
    source_config, info, source_protocol, _ = load_run(source)
    sig = signature(source_config, info, source_protocol)
    spec = driver.episode_spec(info)
    scheme, groups = driver.augmented_scheme(spec), spec[1]
    registry = driver.base.controllers
    manifests, rows, run_data = [], [], []
    checkpoints = {}
    for item in plan["runs"]:
        run = Path(item["path"])
        config, found_info, protocol, stages = load_run(run)
        if signature(config, found_info, protocol) != sig:
            raise ValueError(f"Observation, model or evaluation protocol differs: {run}")
        assert tuple((s["phase"], s["task"]) for s in stages) == tuple(enumerate(TASKS))
        assert [s["steps"] for s in protocol["stages"]] == [1_000_000]*5
        assert config["seed"] == item["seed"]
        assert read(run / "status.json")["status"] == "completed"
        launch = read(run / "launch.json")
        points = []
        for stage in stages:
            point = checkpoint(run, stage)
            digest = sha(point)
            points.append(dict(task=stage["task"], t_env=stage["t_env"], path=str(point), sha256=digest))
            if digest not in checkpoints:
                args = SimpleNamespace(**dict(config, device="cpu", use_cuda=False))
                mac = registry[args.mac](scheme, groups, args)
                mac.agent.load_state_dict(th.load(point,map_location="cpu"))
                mac.agent.eval().requires_grad_(False)
                checkpoints[digest] = mac
        run_data.append(dict(item, run_id=run.name, training_commit=launch["git_commit"], checkpoints=points))

    @th.inference_mode()
    def greedy(mac, batch, legal, valid):
        q = pref.unroll(mac, batch, legal.shape[1])
        if not th.isfinite(q[valid]).all():
            raise ValueError("Non-finite Q on valid decisions")
        return q.masked_fill(~legal, -th.inf).argmax(dim=-1)

    for phase, task in enumerate(TASKS[:-1]):
        source_info = read(output / f"history_{task}.json")
        archive = output / f"history_{task}.th"
        assert sha(archive) == source_info["sha256"]
        episodes = th.load(archive, map_location="cpu")
        assert len(episodes) == source_info["episodes"]
        ma = registry[source_config["mac"]](scheme, groups,
                              SimpleNamespace(**dict(source_config, device="cpu", use_cuda=False)))
        ma.agent.load_state_dict(th.load(source_info["collector_checkpoint"], map_location="cpu"))
        ma.agent.eval().requires_grad_(False)
        counts = defaultdict(lambda:[0,0])
        agents, joint, raw_match, raw_total = 0, 0, 0, 0
        required = {point["sha256"] for run in run_data for point in run["checkpoints"][phase:]}
        for offset in range(0,len(episodes),16):
            chunk = episodes[offset:offset+16]
            batch, _ = pref.batch_episodes(chunk,scheme,groups,"cpu",include_good=False)
            legal, alive = pref.decision_masks(batch)
            valid = alive & (legal.sum(dim=-1) >= 2)
            joint_valid = valid.any(dim=-1)
            agents += int(valid.sum())
            joint += int(joint_valid.sum())
            collected = greedy(ma,batch,legal,valid)
            for index, ep in enumerate(chunk):
                steps = ep["length"]
                mask = valid[index,:steps]
                original = ep["data"]["actions"][:steps].squeeze(-1)
                assert th.equal(ep["data"]["actions_onehot"][:steps].argmax(-1),original)
                raw_match += int(((collected[index,:steps] == original) & mask).sum())
                raw_total += int(mask.sum())
            choices = {digest:greedy(checkpoints[digest],batch,legal,valid) for digest in required}
            for run in run_data:
                ref = choices[run["checkpoints"][phase]["sha256"]]
                for later in range(phase+1,len(TASKS)):
                    flips = valid & (choices[run["checkpoints"][later]["sha256"]] != ref)
                    key = (run["method"],run["seed"],later)
                    counts[key][0] += int(flips.sum())
                    counts[key][1] += int(flips.any(dim=-1).sum())
        assert raw_total == agents and agents and joint
        manifests.append(dict(source_info, eligible_agent_decisions=agents, eligible_joint_decisions=joint,
                              collector_recorded_action_matches=raw_match, collector_decision_count=raw_total))
        for run in run_data:
            for later in range(phase+1,len(TASKS)):
                a,j = counts[(run["method"],run["seed"],later)]
                ref, curr = run["checkpoints"][phase],run["checkpoints"][later]
                rows.append(dict(method=run["method"],seed=run["seed"],run_id=run["run_id"],historical_task=task,
                                 later_stage=TASKS[later],reference_t_env=ref["t_env"],later_t_env=curr["t_env"],
                                 reference_sha256=ref["sha256"],later_sha256=curr["sha256"],
                                 dataset_sha256=source_info["sha256"],episodes=len(episodes),
                                 agent_flips=a,agent_decisions=agents,agent_flip_pct=100*a/agents,
                                 joint_flips=j,joint_decisions=joint,joint_flip_pct=100*j/joint))
    for task in TASKS[:-1]:
        selected = [r for r in rows if r["historical_task"] == task]
        assert len({(r["dataset_sha256"],r["agent_decisions"],r["joint_decisions"]) for r in selected}) == 1
    assert len(rows)==60
    averaged = []
    for method in METHODS:
        for phase, task in enumerate(TASKS[:-1]):
            for later in TASKS[phase+1:]:
                sample = {r["seed"]:r for r in rows if (r["method"],r["historical_task"],r["later_stage"]) ==
                          (method,task,later)}
                assert set(sample)=={2222,3535}
                item = dict(method=method,historical_task=task,later_stage=later,training_seeds=len(sample))
                for field in ("agent_flip_pct","joint_flip_pct"):
                    item.update({f"{field}_seed{seed}":row[field] for seed,row in sample.items()})
                    item[field+"_mean"] = mean(r[field] for r in sample.values())
                averaged.append(item)
    assert len(averaged)==30
    csv_write(output/"flip_rates_by_seed.csv",rows)
    csv_write(output/"flip_rates_comparison.csv",averaged)
    write(output/"audit.json",dict(runs=run_data,datasets=manifests,models_shared_input=True,
                                  analysis_commit=plan["analysis_commit"],rows=len(rows),summary_rows=len(averaged)))
    plot(output,averaged)


def plot(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for method, title in METHODS.items():
        fig, axes = plt.subplots(1,2,figsize=(10,4.1),constrained_layout=True)
        for ax, field, label in zip(axes,("agent_flip_pct_mean","joint_flip_pct_mean"),
                                    ("Agent-level flip rate","Joint-action flip rate")):
            table = np.full((4,4),np.nan)
            for row in rows:
                if row["method"] == method:
                    table[TASKS.index(row["historical_task"]),TASKS.index(row["later_stage"])-1]=row[field]
            cmap=plt.get_cmap("viridis").copy()
            cmap.set_bad("#eeeeee")
            image=ax.imshow(table,cmap=cmap,vmin=0,vmax=100)
            ax.set(xticks=range(4),xticklabels=list("BCDE"),yticks=range(4),yticklabels=list("ABCD"),
                   xlabel="Later checkpoint",ylabel="Historical task",title=label)
            for (i,j), val in np.ndenumerate(table):
                if np.isfinite(val):
                    ax.text(j,i,f"{val:.1f}",ha="center",va="center",color="white" if val<55 else "black")
        fig.colorbar(image,ax=axes,label="Flip rate (%)")
        fig.suptitle(f"TS5-1M | {title} | mean over seeds 2222 and 3535")
        fig.savefig(output/f"{method}_flip_matrix.png",dpi=175)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan",type=Path)
    parser.add_argument("--collect",choices=list("ABCD"))
    args = parser.parse_args()
    data = read(args.plan)
    if args.collect:
        collect(data,args.plan.parent,args.collect)
    else:
        score(data,args.plan.parent)

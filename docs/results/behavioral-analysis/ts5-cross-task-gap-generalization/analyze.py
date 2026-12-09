"""Compare TS5 single-task Q rankings on fixed source- or target-task histories."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np


TASKS = "ABCDE"
SEEDS = (2222, 3535)
BIN_EDGES = (0.25, 0.5, 1.0, 1.5)
BINS = ("[0,0.25)", "[0.25,0.5)", "[0.5,1)", "[1,1.5)", "[1.5,inf)")
FAMILIES = ("all", "stop_or_move_pair", "attack_vs_stop_or_move", "attack_pair")
COUNTS = ("legal_pairs", "target_ties", "source_ties_eligible", "target_near_ties",
          "near_tie_agreements", "agreements")
NEAR_TIE = 1e-3
BOOTSTRAPS = 4000
BOOTSTRAP_SEED = 1208


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def historical_module(plan):
    path = Path(plan["historical_dir"]) / "evaluate_flips.py"
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != plan["historical_helper_sha256"]:
        raise ValueError(f"Historical helper changed: {path}")
    return SimpleNamespace(**runpy.run_path(str(path)))


def load_panel(plan, history, base, task, th):
    directory = Path(plan.get("history_e_dir", base)) if task == "E" else Path(plan["historical_dir"])
    metadata = history.read(directory / f"history_{task}.json")
    archive = directory / f"history_{task}.th"
    if history.sha(archive) != metadata["sha256"]:
        raise ValueError(f"History SHA-256 mismatch: {archive}")
    episodes = th.load(archive, map_location="cpu")
    observed = [{k: ep[k] for k in ("seed", "index", "length", "won")} for ep in episodes]
    expected_ids = [(seed, i) for seed in metadata["settings"]["seeds"]
                    for i in range(metadata["settings"]["episodes_per_seed"])]
    if (len(episodes) != 128 or metadata["episodes"] != 128 or observed != metadata["episodes_manifest"]
            or [(r["seed"], r["index"]) for r in observed] != expected_ids
            or metadata["archived_win_matches"] != 128 or metadata["archived_length_matches"] != 128):
        raise ValueError(f"Incomplete or incompatible history: {archive}")
    return episodes, dict(metadata, archive=str(archive))


def expert(item, history, th, spec, driver, signature, evaluation_protocol):
    path = Path(item["path"])
    config, info, protocol, stages = history.load_run(path)
    task, seed = item["task"], item["seed"]
    stage, = stages
    launch = history.read(path / "launch.json")
    request = launch["request"]
    found = history.signature(config, info, protocol)
    found.pop("evaluation")
    if (found != signature
            or config["seed"] != seed or history.read(path / "status.json")["status"] != "completed"
            or (stage["phase"], stage["task"], stage["start"]) != (0, task, 0)
            or not 0 <= stage["t_env"] - 1_000_000 < info["episode_limit"]
            or protocol["stages"][0] != dict(task=task, steps=1_000_000)
            or protocol["algorithm"] != "vdn_1ff" or protocol["replay_on_switch"] != "ft"
            or protocol["epsilon_on_switch"] != "per_task" or request.get("parent") is not None):
        raise ValueError(f"Incompatible expert: {path}")
    if item["reused"]:
        execution = [json.loads(line) for line in (path / "phase_execution.jsonl").read_text().splitlines()]
        if (request["preference_role"] != "shared-prefix" or len(execution) != 1
                or execution[0]["replay_task_episodes"].keys() != {task} or task != "A"):
            raise ValueError(f"Incompatible shared prefix: {path}")
    elif len(protocol["stages"]) != 1 or protocol["method"] != "baseline":
        raise ValueError(f"Candidate was not a single-task VDN-FT run: {path}")
    point = history.checkpoint(path, stage)
    outcomes = history.evaluated_outcomes(path, 0, task, stage["t_env"])
    wins = sum(ep["won"] for ep in outcomes)
    expected = driver.evaluation_settings(evaluation_protocol, task, focus=True)
    keys = [(ep["seed"], ep["index"]) for ep in outcomes]
    expected_keys = [(seed, i) for seed in expected["seeds"] for i in range(expected["episodes_per_seed"])]
    if keys != expected_keys or wins / len(outcomes) != stage["win_rates"][task]:
        raise ValueError(f"Expert home task evaluation mismatch: {path}")
    settings = dict(**item, run_id=path.name, checkpoint=str(point), sha256=history.sha(point),
                    config_path=str(path / "config.json"), config_sha256=history.sha(path / "config.json"),
                    protocol_path=str(path / "protocol.json"), protocol_sha256=history.sha(path / "protocol.json"),
                    training_commit=launch["git_commit"], t_env=stage["t_env"],
                    win_rate=wins / len(outcomes), wins=wins, eval_episodes=len(outcomes),
                    evaluation_seeds=sorted({ep["seed"] for ep in outcomes}),
                    settings={k: config[k] for k in (
                        "agent", "rnn_hidden_dim", "mixer", "learner", "double_q", "optimizer",
                        "lr", "gamma", "batch_size", "buffer_size", "epsilon_start", "epsilon_finish",
                        "epsilon_anneal_time", "epsilon_on_switch", "replay_on_switch")},
                    phase_execution=stage)
    return controller(th, driver, spec, config, point), settings


def controller(th, driver, spec, config, point):
    mac = driver.base.controllers[config["mac"]](
        driver.augmented_scheme(spec), spec[1],
        SimpleNamespace(**dict(config, device="cpu", use_cuda=False)))
    mac.agent.load_state_dict(th.load(point, map_location="cpu"))
    mac.agent.eval().requires_grad_(False)
    return mac


def pair_counts(source, target, legal, scale_s, scale_t, attack_offset):
    """Return counts by bin, action family, and outcome for one episode."""
    a, b = np.triu_indices(source.shape[-1], 1)
    decisions, pairs = np.nonzero(legal[:, a] & legal[:, b])
    a, b = a[pairs], b[pairs]
    ds = source[decisions, a] - source[decisions, b]
    dt = target[decisions, a] - target[decisions, b]
    bins = np.searchsorted(BIN_EDGES, np.abs(ds) / scale_s[decisions], side="right")
    families = 1 + (a >= attack_offset).astype(int) + (b >= attack_offset)
    target_ties = dt == 0
    near_ties = (~target_ties) & (np.abs(dt) / scale_t[decisions] <= NEAR_TIE)
    agreements = (~target_ties) & (np.sign(ds) == np.sign(dt))
    selectors = (np.ones_like(target_ties), target_ties, (ds == 0) & ~target_ties,
                 near_ties, agreements & near_ties, agreements)
    cube = np.empty((len(BINS), len(FAMILIES), len(COUNTS)), dtype=np.int64)
    for col, mask in enumerate(selectors):
        by_family = np.bincount(
            bins[mask] * (len(FAMILIES) - 1) + families[mask] - 1,
            minlength=len(BINS) * (len(FAMILIES) - 1)).reshape(len(BINS), -1)
        cube[:, 1:, col] = by_family
        cube[:, 0, col] = by_family.sum(axis=1)
    expected = (legal.sum(axis=1) * (legal.sum(axis=1) - 1) // 2).sum()
    if cube[:, 0, 0].sum() != expected:
        raise ValueError("The legal pair denominator failed its combinatorial check")
    return cube


def directed_tasks(panel, other, state_distribution):
    """Map the trajectory task and other task to source and target in that order."""
    if state_distribution == "source":
        return panel, other
    if state_distribution == "target":
        return other, panel
    raise ValueError(f"Unknown state distribution: {state_distribution}")


def collect_scores(base, plan, history, smoke=False):
    state_distribution = plan.get("state_distribution", "target")
    source_panel = state_distribution == "source"
    collector = Path(plan["collector"])
    th, driver, pref = history.initialize(Path(plan["repo"]), collector)
    from learners.ranking_preference import reference_scale
    config, info, protocol, _ = history.load_run(collector)
    spec = driver.episode_spec(info)
    scheme, groups = driver.augmented_scheme(spec), spec[1]
    signature = history.signature(config, info, protocol)
    signature.pop("evaluation")
    models, manifests = {}, []
    for item in plan["experts"]:
        if not smoke or source_panel or item["reused"]:
            key = item["seed"], item["task"]
            models[key], settings = expert(item, history, th, spec, driver, signature, protocol)
            manifests.append(settings)
    if len(models) != (2 if smoke and not source_panel else 10) or len({doc["sha256"] for doc in manifests}) != len(models):
        raise ValueError("Missing or duplicate expert weights")

    panels = "ABE" if smoke else TASKS
    count_table = np.zeros((5, 128, 2, 5, 5, 4, 6), dtype=np.int64)
    top1 = np.zeros((5, 128, 2, 5, 2), dtype=np.int64)
    datasets = []
    prior = read(Path(plan["historical_dir"]) / "audit.json")
    expected_counts = {d["task"]: d["eligible_agent_decisions"] for d in prior["datasets"]}

    def evaluate(mac, batch, legal, valid):
        q = pref.unroll(mac, batch, legal.shape[1])
        if not th.isfinite(q[valid]).all():
            raise ValueError("Non-finite Q on a real decision")
        _, _, scale = reference_scale(q, legal, 0.1)
        greedy = q.masked_fill(~legal, -th.inf).argmax(dim=-1)
        return q.numpy(), scale.squeeze(-1).numpy(), greedy.numpy()

    with th.inference_mode():
        for panel in panels:
            t = TASKS.index(panel)
            episodes, meta = load_panel(plan, history, base, panel, th)
            others = ([("B" if panel == "A" else "A") if source_panel else "A"] if smoke
                      else [task for task in TASKS if task != panel])
            checkpoint = Path(meta["collector_checkpoint"])
            if history.sha(checkpoint) != meta["collector_checkpoint_sha256"]:
                raise ValueError(f"Collector weight SHA-256 mismatch: {checkpoint}")
            behavior = controller(th, driver, spec, config, checkpoint)
            if smoke:
                episodes = episodes[:2]
            valid_total = joint_total = collector_matches = 0
            for offset in range(0, len(episodes), 16):
                chunk = episodes[offset:offset + 16]
                batch, _ = pref.batch_episodes(chunk, scheme, groups, "cpu", include_good=False)
                legal, alive = pref.decision_masks(batch)
                valid = alive & (legal.sum(dim=-1) >= 2)
                _, _, recorded_greedy = evaluate(behavior, batch, legal, valid)
                valid_np, legal_np = valid.numpy(), legal.numpy()
                values = {key: evaluate(mac, batch, legal, valid) for key, mac in models.items()}
                for i, episode in enumerate(chunk):
                    index, length = offset + i, episode["length"]
                    mask = valid_np[i, :length]
                    n = int(mask.sum())
                    valid_total += n
                    joint_total += int(mask.any(axis=-1).sum())
                    actual = episode["data"]["actions"][:length].squeeze(-1).numpy()
                    one_hot = episode["data"]["actions_onehot"][:length].argmax(-1).numpy()
                    if not np.array_equal(one_hot, actual) or not legal_np[i, :length][mask][
                            np.arange(n), actual[mask]].all():
                        raise ValueError(f"Invalid recorded action or previous action encoding: {panel}/{index}")
                    collector_matches += int((recorded_greedy[i, :length][mask] == actual[mask]).sum())
                    legal_ep = legal_np[i, :length][mask]
                    for s, seed in enumerate(SEEDS):
                        for other in others:
                            source, target = directed_tasks(panel, other, state_distribution)
                            target_key = (SEEDS[1 - s], "A") if smoke and not source_panel else (seed, target)
                            tq, ts, tg = (arr[i, :length][mask] for arr in values[target_key])
                            sq, ss, sg = (arr[i, :length][mask] for arr in values[seed, source])
                            j = TASKS.index(other)
                            counts = pair_counts(sq, tq, legal_ep, ss, ts, info["action_layout"]["attack_offset"])
                            count_table[t, index, s, j] = counts
                            top1[t, index, s, j] = (int((sg == tg).sum()), n)
            if collector_matches != valid_total or not valid_total:
                raise ValueError(f"Collector/RNN replay mismatch for {panel}: {collector_matches}/{valid_total}")
            if not smoke and panel in expected_counts and valid_total != expected_counts[panel]:
                raise ValueError(f"Historical decision count mismatch for {panel}")
            datasets.append(dict(meta, analyzed_episodes=len(episodes), effective_agent_decisions=valid_total,
                                 effective_joint_decisions=joint_total, collector_top1_matches=collector_matches))
    return count_table, top1, datasets, manifests, signature


def run_mode(base, mode):
    plan = read(base / "plan.json")
    history = historical_module(plan)
    if mode == "collect-e":
        os.environ["SC2PATH"] = str(Path(plan["repo"]) / "runtime" / "SMACv2StarCraftII")
        history.collect(plan, base, "E")
        return
    counts, top1, datasets, experts, signature = collect_scores(base, plan, history, smoke=mode == "smoke")
    if mode == "smoke":
        # A hand-computed case covers a source tie, a target tie, and all three action families.
        source = np.array([[0., 0., 2., 4.]])
        target = np.array([[0., 1., 1., 3.]])
        test = pair_counts(source, target, np.ones_like(source, dtype=bool), np.ones(1), np.ones(1), 2)
        np.testing.assert_array_equal(test[:, 0].sum(axis=0), [6, 1, 1, 0, 0, 4])
        json_write(base / "smoke.json", dict(
            verified=True, state_distribution=plan.get("state_distribution", "target"), fixed_histories=[dict(task=row["task"], episodes=row["analyzed_episodes"],
                decisions=row["effective_agent_decisions"]) for row in datasets],
            models=experts, legal_pairs=int(counts[..., 0, 0].sum())))
        return
    from summarize import summarize

    summarize(base, plan, history, counts, top1, datasets, experts, signature)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--mode", choices=("collect-e", "smoke", "evaluate"), default="evaluate")
    options = parser.parse_args()
    run_mode(options.base, options.mode)

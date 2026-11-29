"""Replay archived SZC memory blocks and branch one frozen-policy action."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch as th

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "drivers/continual")]
from verify_smacv2_counterfactual import FrozenPolicy, add_action, add_observation
from verify_smacv2_replay import global_rng, new_seeded_env, portable, read, sha, write

TASKS = ("stalker", "zealot", "colossus")
TRAIN_SEEDS = (2222, 3535)
CUTS = (0.25, 0.5, 1.0, 1.5)
FIELDS = ("state", "obs", "avail_actions")
SAMPLING_SEED = 20261129
ATOL = 1e-6


def plan(out, runs, previous=None, *, warm_games=False, samples=20, workers=1):
    inputs = {}
    for train_seed in TRAIN_SEEDS:
        for phase, task in enumerate(TASKS):
            role = "S" if not phase else "k1w"
            run = runs / f"szc_vdn64_tkpr_k1_shared_20261117_{role}_seed{train_seed}_attempt001"
            pool = run / "action_set_memory" / f"phase{phase:04d}"
            summary = read(pool / "summary.json")
            source = dict(task=task, train_seed=train_seed, run=str(run), phase=phase,
                          gamma=read(run / "config.json")["gamma"],
                          training_commit=read(run / "launch.json")["git_commit"],
                          blocks=summary["blocks"])
            files = dict(checkpoint=run / summary["reference_checkpoint"],
                         config=run / "config.json", protocol=run / "protocol.json",
                         env_info=run / "env_info.json", summary=pool / "summary.json",
                         success=pool / "success.th", failure=pool / "failure.th")
            source["files"] = {key: dict(path=str(path), sha256=sha(path)) for key, path in files.items()}
            inputs[f"{task}-{train_seed}"] = source
    if previous:
        pilot = read(previous / "public" / "completion.json")
        if not pilot["complete"] or read(previous / "manifest.json")["sources"] != inputs:
            raise ValueError("Expansion requires a complete Pilot with identical input provenance")
    out.mkdir(parents=True)
    scripts = (Path(__file__), Path(__file__).with_name("summarize.py"),
               ROOT / "scripts/verify_smacv2_replay.py", ROOT / "scripts/verify_smacv2_counterfactual.py")
    snapshot = out / "source"
    snapshot.mkdir()
    for path in scripts:
        (snapshot / path.name).write_bytes(path.read_bytes())
    write(out / "manifest.json", dict(
        run_id=out.name, code_commit=subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        source_sha256={path.name: sha(path) for path in scripts},
        previous=str(previous) if previous else None, episodes_per_block=6 if previous else 4,
        pairs_per_task_seed_bin=samples if previous else 10, sample_seed=SAMPLING_SEED,
        warm_games=warm_games, workers=workers, runtime={
            name: sha(ROOT / "runtime/SMACv2StarCraftII" / name) for name in (
                "Versions/Base75689/SC2_x64", "Maps/SMAC_Maps/32x32_flat.SC2Map"
            )
        },
        abs_tolerance=ATOL, sources=inputs))
    common = dict(cwd=str(ROOT), queue=out.name, queue_limit=2,
                  resources={"ram_mib": 1800 * workers}, metadata={"results": str(out)})
    jobs = []
    for key, source in inputs.items():
        for block, spec in enumerate(source["blocks"]):
            env_seed = spec["seed"]
            jobs.append(dict(common, id=f"{out.name}-{key}-{env_seed}", type="evaluation",
                             dependencies=[], argv=[sys.executable, str(Path(__file__)),
                                "run", str(out), key, str(block)]))
    jobs.append(dict(common, id=f"{out.name}-summary", type="summary", dependency_mode="terminal",
                     dependencies=[job["id"] for job in jobs], argv=[
                         sys.executable, str(scripts[1]), str(out)]))
    write(out / "plan.json", dict(id=out.name, tasks=jobs))


def observation(env):
    # get_obs mutates the visibility cache and consumes Python/NumPy RNG.
    return dict(state=np.asarray(env.get_state(), dtype=np.float32),
                avail_actions=np.asarray(env.get_avail_actions(), dtype=np.int32),
                obs=np.asarray(env.get_obs(), dtype=np.float32))


class ReplayAudit:
    def __init__(self):
        self.errors = dict(state=0., obs=0., avail_actions=0., reward=0.)
        self.frames = 0
        self.transitions = 0

    def compare(self, key, actual, expected, episode, step):
        actual, expected = np.asarray(actual), np.asarray(expected)
        if actual.shape != expected.shape:
            raise ValueError(f"Shape mismatch {key}: episode {episode} t={step}")
        error = float(np.max(np.abs(actual.astype(np.float64) - expected)))
        self.errors[key] = max(self.errors[key], error)
        if not np.isfinite(error) or error > (0.0 if key == "avail_actions" else ATOL):
            raise ValueError(f"Replay mismatch {key}: episode {episode} t={step}, error={error}")

    def frame(self, frame, history, step):
        for key in FIELDS:
            self.compare(key, frame[key], history["data"][key][step], history["index"], step)
        self.frames += 1

    def transition(self, history, step, reward, done, info):
        self.compare("reward", np.float32(reward), history["data"]["reward"][step, 0],
                     history["index"], step)
        terminal = step + 1 == history["length"]
        stored = bool(history["data"]["terminated"][step, 0])
        if (terminal != bool(done) or stored != (bool(done) and not info.get("episode_limit", False))
                or (terminal and bool(info.get("battle_won", False)) != history["won"])):
            raise ValueError(f"Replay terminal mismatch: episode {history['index']} t={step}")
        self.transitions += 1

    def record(self):
        return dict(frames=self.frames, transitions=self.transitions, max_abs_error=self.errors)


def check_env(env):
    if env.force_restarts:
        raise RuntimeError("SC2 forced restart invalidates the rollout")


class GameProcess:
    """Reuse an SC2 process across sessions that each create a new seeded game."""
    def __init__(self):
        self.process = None
        self.config = None

    def close(self):
        if self.process is not None:
            self.process.close()
        self.process = self.config = None


@contextmanager
def environment(cfg, task, seed, reusable=None):
    from pysc2 import run_configs
    from pysc2.lib.remote_controller import RemoteController

    env = new_seeded_env(cfg["env_args"], task, seed)
    launches = []
    create = RemoteController.create_game

    def capture(controller, request):
        launches.append(request.random_seed if request.HasField("random_seed") else None)
        return create(controller, request)

    try:
        with patch.object(RemoteController, "create_game", capture):
            if reusable and reusable.process is not None:
                reusable.process.controller.leave()
                with patch.object(run_configs, "get", return_value=reusable.config):
                    with patch.object(reusable.config, "start", return_value=reusable.process):
                        yield env, launches
            else:
                yield env, launches
    finally:
        if reusable is None:
            env.close()
        else:
            raw = env.wrapped.env
            process = raw._sc2_proc
            if process is not None:
                reusable.process = process
                reusable.config = raw._run_config


def state_fingerprint(env, frame):
    raw = env.wrapped.env
    # Do not call get_obs again. Preserve the historical visibility-cache update order.
    units = raw._obs.observation
    digest = hashlib.sha256(units.SerializeToString(deterministic=True))
    for key in FIELDS:
        digest.update(frame[key].tobytes())
    digest.update(np.asarray(raw.obs_enemies).tobytes())
    digest.update(json.dumps(portable([raw.enemy_tags, raw.episode_config, global_rng()]),
                             sort_keys=True).encode())
    return digest.hexdigest()


def decision(mac, batch, step):
    q = mac.forward(batch, step, test_mode=True)[0]
    mask = batch["avail_actions"][0, step].bool()
    masked = q.masked_fill(~mask, -th.inf)
    return q, mask, masked.argmax(-1).tolist()


def rank(q, mask):
    from learners.ranking_preference import reference_scale

    masked = q.masked_fill(~mask, -th.inf)
    top1 = masked.argmax(dim=-1, keepdim=True)
    top2 = masked.scatter(-1, top1, -th.inf).argmax(dim=-1, keepdim=True)
    gap = (q.gather(-1, top1) - q.gather(-1, top2)) / reference_scale(q, mask, 0.1)[2]
    return top1.squeeze(-1), top2.squeeze(-1), gap.squeeze(-1)


def candidates(policy, episodes, excluded):
    by_bin = defaultdict(list)
    for ep in episodes:
        mac, batch = policy.episode()
        for step in range(ep["length"]):
            data = ep["data"]
            add_observation(batch, {key: data[key][step] for key in FIELDS}, step)
            q, mask, greedy = decision(mac, batch, step)
            if greedy != data["actions"][step, :, 0].tolist() or not th.isfinite(q).all():
                raise ValueError(f"Frozen policy fails archived greedy action at {ep['index']}/{step}")
            top1, top2, gap = rank(q, mask)
            active = (mask.sum(-1) >= 2) & ~mask[:, 0]
            for agent in active.nonzero().flatten().tolist():
                if (ep["index"], step, agent) in excluded:
                    continue
                g = float(gap[agent])
                bucket = int(np.searchsorted(CUTS, g, side="right"))
                by_bin[bucket].append(dict(episode=ep["index"], step=step, agent=agent,
                                           gap=g, bin=bucket, top1=int(top1[agent]),
                                           top2=int(top2[agent]), q1=float(q[agent, top1[agent]]),
                                           q2=float(q[agent, top2[agent]])))
            add_action(batch, greedy, step)
    return by_bin


def matched_episode(env, history, audit, *, policy=None, targets=None):
    env.reset()
    length = history["length"]
    mac, batch = policy.episode() if policy else (None, None)
    rewards, checkpoints = [], {}
    for step in range(length + 1):
        frame = observation(env)
        audit.frame(frame, history, step)
        check_env(env)
        if step == length:
            break
        actions = history["data"]["actions"][step, :, 0].tolist()
        if policy:
            add_observation(batch, frame, step)
            q, _, greedy = decision(mac, batch, step)
            if greedy != actions:
                raise ValueError(f"Online baseline differs from source at {history['index']}/{step}")
            actions = greedy
            if step in targets:
                checkpoints[step] = dict(state=state_fingerprint(env, frame), actions=actions,
                                         q=q.clone(), hidden=mac.hidden_states.clone(),
                                         loop=int(env.wrapped.env._obs.observation.game_loop))
            add_action(batch, actions, step)
        reward, done, info = env.step(actions)
        audit.transition(history, step, reward, done, info)
        rewards.append(float(reward))
    return dict(rewards=rewards, targets=checkpoints, won=bool(info["battle_won"]),
                timeout=bool(info.get("episode_limit", False)))


def intervene(cfg, task, seed, policy, histories, site, expected, reusable=None):
    audit = ReplayAudit()
    reused = reusable is not None and reusable.process is not None
    result = dict(status="invalid", reused_sc2_process=reused, **site)
    length = len(histories)
    target, agent = site["step"], site["agent"]
    try:
        with environment(cfg, task, seed, reusable) as (env, launches):
            for preceding in histories[:-1]:
                matched_episode(env, preceding, audit)
            history = histories[-1]
            env.reset()
            if launches != [seed]:
                raise ValueError(f"Expected one SC2 create seed {seed}, got {launches}")
            mac, batch = policy.episode()
            rewards = []
            for step in range(policy.episode_limit):
                frame = observation(env)
                check_env(env)
                if step <= target:
                    audit.frame(frame, history, step)
                add_observation(batch, frame, step)
                q, legal, actions = decision(mac, batch, step)
                if step < target and actions != history["data"]["actions"][step, :, 0].tolist():
                    raise ValueError("Replay prefix no longer matches frozen policy")
                if step == target:
                    actual_hash = state_fingerprint(env, frame)
                    result.update(target_sha256_b=actual_hash, target_game_loop=expected["loop"])
                    if (actual_hash != expected["state"] or actions != expected["actions"]
                            or not th.equal(q, expected["q"])
                            or not th.equal(mac.hidden_states, expected["hidden"])):
                        raise ValueError("Paired target state, Q or hidden mismatch")
                    top1, top2, gap = rank(q, legal)
                    if (int(top1[agent]), int(top2[agent]), float(gap[agent])) != (
                            site["top1"], site["top2"], site["gap"]):
                        raise ValueError("Online ranking differs from sample")
                    actions = list(actions)
                    actions[agent] = site["top2"]
                    result.update(joint_a=expected["actions"], joint_b=actions)
                if not all(legal[i, action] for i, action in enumerate(actions)):
                    raise ValueError("Illegal action")
                reward, done, info = env.step(actions)
                check_env(env)
                add_action(batch, actions, step)
                if step < target:
                    audit.transition(history, step, reward, done, info)
                else:
                    rewards.append(float(reward))
                if done:
                    break
            if not done or not rewards:
                raise ValueError("Missing environment terminal signal")
            result.update(status="verified", rewards_b=rewards, win_b=bool(info["battle_won"]),
                          timeout_b=bool(info.get("episode_limit", False)), sc2_seed=launches[0])
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result.update(audit_b=audit.record(), preceding_episodes=length - 1)
    return result


@th.inference_mode()
def run(out, key, block):
    manifest = read(out / "manifest.json")
    for path in (Path(__file__), ROOT / "scripts/verify_smacv2_replay.py",
                 ROOT / "scripts/verify_smacv2_counterfactual.py"):
        if sha(path) != manifest["source_sha256"][path.name]:
            raise ValueError(f"Source modified since submission: {path}")
    source = manifest["sources"][key]
    files = {name: Path(item["path"]) for name, item in source["files"].items()}
    for name, path in files.items():
        if sha(path) != source["files"][name]["sha256"]:
            raise ValueError(f"Source modified since submission: {path}")
    task, spec = source["task"], source["blocks"][block]
    seed, size = spec["seed"], len(source["blocks"])
    dest = out / f"{key}-{seed}"
    dest.mkdir()
    os.environ["MARL_PROTOCOL"] = str(files["protocol"])
    th.set_num_threads(1)
    cfg = read(files["config"])
    policy = FrozenPolicy(Path(source["run"]), files["checkpoint"], read(files["env_info"]))
    histories = []
    for name in ("success", "failure"):
        archive = th.load(files[name], map_location="cpu")
        histories.extend(ep for ep in archive["episodes"] if ep["seed"] == seed)
    histories.sort(key=lambda ep: ep["index"])
    limit = manifest["episodes_per_block"]
    histories = histories[:limit]
    for ep in histories:
        ep["data"] = {key: value.numpy() for key, value in ep["data"].items()}
    if [ep["index"] for ep in histories] != list(range(limit)):
        raise ValueError("Archive is missing a required episode in its reset sequence")
    excluded = set()
    if manifest["previous"]:
        prior = Path(manifest["previous"]) / dest.name / "selection.json"
        excluded = {(s["episode"], s["step"], s["agent"]) for s in read(prior)["sites"]}
    options = candidates(policy, histories, excluded)
    rng = np.random.default_rng(np.random.SeedSequence([SAMPLING_SEED, seed, source["phase"], limit]))
    picks = []
    for bucket in range(len(CUTS) + 1):
        n, rem = divmod(manifest["pairs_per_task_seed_bin"], size)
        quota = n + ((block + bucket) % size < rem)
        pool = options[bucket]
        order = rng.permutation(len(pool))[:quota]
        picks.extend(dict(pool[i], env_seed=seed, task=task, train_seed=source["train_seed"],
                          source_episode_id=f"{key}:{seed}:{pool[i]['episode']}",
                          gamma=source["gamma"], baseline_sha256=source["files"]["checkpoint"]["sha256"])
                     for i in order)
    picks.sort(key=lambda site: (site["episode"], site["step"], site["agent"]))
    write(dest / "selection.json", dict(sites=picks, eligible=[len(options[b]) for b in range(5)]))
    targets = defaultdict(set)
    for site in picks:
        targets[site["episode"]].add(site["step"])
    baseline = {}
    audit = ReplayAudit()
    with environment(cfg, task, seed) as (env, launches):
        for ep in histories:
            index = ep["index"]
            baseline[index] = matched_episode(env, ep, audit, policy=policy, targets=targets[index])
        if launches != [seed]:
            raise ValueError(f"Unexpected SC2 seeds {launches}")
        write(dest / "baseline_audit.json", dict(**audit.record(), launches=launches,
              sc2_version=portable(env.wrapped.env.version), episodes=len(histories),
              force_restarts=env.force_restarts))
    warm_games = manifest.get("warm_games", False)
    workers = min(manifest.get("workers", 1), len(picks))
    args = (cfg, task, seed, policy, histories, baseline, warm_games)
    if workers <= 1:
        run_pairs(*args, picks, dest / "pairs.jsonl")
        return
    ctx = mp.get_context("fork")
    shards = [dest / f"pairs-worker-{i}.jsonl" for i in range(workers)]
    processes = [ctx.Process(target=run_pairs, args=(*args, picks[i::workers], path))
                 for i, path in enumerate(shards)]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    if any(process.exitcode != 0 for process in processes):
        raise RuntimeError(f"Pair worker failed: {[process.exitcode for process in processes]}")
    rows = [json.loads(line) for shard in shards for line in shard.read_text().splitlines()]
    rows.sort(key=lambda row: (row["episode"], row["step"], row["agent"]))
    with (dest / "pairs.jsonl").open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


@th.inference_mode()
def run_pairs(cfg, task, seed, policy, histories, baseline, warm_games, picks, pair_file):
    reusable = GameProcess() if warm_games else None
    try:
        with pair_file.open("x", buffering=1) as stream:
            for site in picks:
                i = site["episode"]
                base = baseline[i]
                expected = base["targets"][site["step"]]
                args = (cfg, task, seed, policy, histories[:i + 1], site, expected)
                row = intervene(*args, reusable=reusable)
                if row["status"] != "verified" and row["reused_sc2_process"]:
                    warm_error = row["error"]
                    with pair_file.with_suffix(".retries.jsonl").open("a") as retries:
                        retries.write(json.dumps(row, allow_nan=False) + "\n")
                    reusable.close()
                    row = intervene(*args, reusable=reusable)
                    row["warm_retry_error"] = warm_error
                row.update(target_sha256_a=expected["state"], win_a=base["won"], timeout_a=base["timeout"],
                           rewards_a=base["rewards"][site["step"]:])
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                if row["status"] != "verified":
                    print(row["error"], flush=True)
    finally:
        if reusable is not None:
            reusable.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    submit = subs.add_parser("plan")
    submit.add_argument("out", type=Path)
    submit.add_argument("--runs", required=True, type=Path)
    submit.add_argument("--previous", type=Path)
    submit.add_argument("--warm-games", action="store_true")
    submit.add_argument("--workers", type=int, default=1)
    submit.add_argument("--samples", type=int, default=20,
                        help="Additional pairs per task, train seed and gap bin for expansion")
    execute = subs.add_parser("run")
    execute.add_argument("out", type=Path)
    execute.add_argument("source")
    execute.add_argument("block", type=int)
    args = parser.parse_args()
    if args.command == "plan":
        previous = args.previous.resolve() if args.previous else None
        if args.workers < 1 or args.samples < 1:
            parser.error("worker and sample counts must be positive")
        plan(args.out.resolve(), args.runs.resolve(), previous, warm_games=args.warm_games,
             samples=args.samples, workers=args.workers)
    else:
        run(args.out.resolve(), args.source, args.block)

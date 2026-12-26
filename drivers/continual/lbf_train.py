"""Continual VDN, QMIX and QMIX-Attn training and success-rate evaluation for Level-Based Foraging."""

import argparse
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import random
from statistics import mean
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import torch as th
from continual_methods import routing
import yaml

from common.checkpoints import cpu_snapshot, save_models
from common.evaluation import seed_blocks
from common.metrics import Metrics
from common.records import append, attach_legacy_metrics, write
from common.runtime import (
    episode_spec, log_task_epsilon, restore_rng, rng_state, td_sample, write_sequence_status,
)
from components.episode_buffer import ReplayBuffer
from components.task_replay import log_first_replay_batch, make_replay_buffer, start_replay_task
from controllers import REGISTRY as controllers
from common.pear import METHOD as PEAR_METHOD, evaluation_policy, task_block, validate_episode_selection
from drivers.continual.memory import History, PreferenceHistory
from drivers.continual.memory.collection import collect_from_buffer
from drivers.continual.memory.cpr_simple import initialize_pool, update_pool
from drivers.continual.memory.episodes import pack_episode
from learners import REGISTRY as learners
from learners.action_set_preference import unroll
from learners.ranking_preference import RankingPreference
from learners.value_cloning import METHOD as VALUE_CLONING_METHOD, ValueCloningPreference
from runners.episode_runner import EpisodeRunner
from utils.logging import Logger
from utils.algorithm_presets import load_algorithm_preset


def config(protocol, seed, out):
    cfg = yaml.safe_load((ROOT / "src/config/default.yaml").read_text())
    cfg.update(load_algorithm_preset(ROOT, protocol["algorithm"]))
    use_cuda = th.cuda.is_available()
    cfg.update(
        env="lbf", env_args=dict(seed=seed), seed=seed, use_cuda=use_cuda,
        device="cuda:0" if use_cuda else "cpu", local_results_path=str(out),
        algorithm=protocol["algorithm"], method=protocol["method"],
        architecture=protocol.get("architecture", "padding"),
        replay_on_switch=protocol["replay_on_switch"],
        er_history_episodes_per_task=protocol.get("er_history_episodes_per_task"),
        epsilon_on_switch=protocol["epsilon_on_switch"],
        t_max=sum(stage["steps"] for stage in protocol["stages"]),
    )
    if protocol.get("continual_method"):
        cfg["continual_method"] = protocol["continual_method"]
    return cfg


@contextmanager
def greedy_runner(args, spec, scheme, reference, task, seed, episodes):
    # Construction and action selection must not consume the training RNG streams.
    state = rng_state()
    try:
        rollout_args = SimpleNamespace(**vars(args))
        rollout_args.device, rollout_args.use_cuda, rollout_args.seed = "cpu", False, seed
        rollout_args.env_args = dict(task=task, seed=seed)
        rollout_args.test_nepisode = episodes
        mac = controllers[args.mac](scheme, spec[1], rollout_args)
        mac.agent.load_state_dict(reference)
        mac.agent.eval()
        runner = EpisodeRunner(rollout_args, Logger(logging.getLogger("lbf_eval")))
        try:
            runner.setup(*spec, mac)
            with th.no_grad():
                yield runner
        finally:
            runner.close_env()
    finally:
        restore_rng(state)


def evaluation_rows(args, spec, scheme, reference, protocol, task, settings, episodes=None, continual=None):
    """Independent greedy per-task rollout block; used by training and final evaluation."""
    def probe(name, state, seed_offset):
        return greedy_runner(args, spec, scheme, state, name, (args.seed + seed_offset) % (2 ** 31),
                             continual.probe_nepisode)

    heads, meta = routing.route(continual, reference, task, probe)
    outcomes = []
    block = task_block(protocol, task, settings)
    for seed, count in seed_blocks(block, episodes):
        with greedy_runner(args, spec, scheme, reference, task, seed, count) as evaluator:
            if heads:
                continual.wrap_eval_mac(evaluator.mac, heads)
            for index in range(count):
                evaluator.run(test_mode=True)
                success = bool(evaluator.last_episode_info["success"])
                outcomes.append(dict(seed=seed, index=index, length=evaluator.t, success=success))
    successes = sum(ep["success"] for ep in outcomes)
    return dict(task=task, successes=successes, episodes=len(outcomes),
                success_rate=successes / len(outcomes), outcomes=outcomes, **meta)


def collect_memory(args, spec, scheme, reference, task, phase, checkpoint, success_rate, settings, out,
                   *, mac=None, buffer=None):
    default_selection = "td_top_return" if args.method in (PEAR_METHOD, VALUE_CLONING_METHOD) else "win_only"
    resolved = validate_episode_selection(settings, default_selection=default_selection)
    if resolved["episode_selection"] == "td_top_return":
        if mac is None or buffer is None:
            raise ValueError("td_top_return memory collection requires mac and stage-end TD buffer")
        pool = collect_from_buffer(
            mac, scheme, spec[1], buffer, task, phase, checkpoint, resolved, out,
        )
        pool = initialize_pool(pool, success_rate)
        History.save(PreferenceHistory.phase_path(out, phase) / "success.th", pool)
        return pool
    successful, failed, blocks = [], [], []
    target = resolved["success_episodes"]
    offsets = settings["seed_offsets"]
    for block, offset in enumerate(offsets, start=1):
        seed = (args.seed + offset) % 2**31
        quota = (target * block + len(offsets) - 1) // len(offsets)
        attempts = settings["attempts_per_seed"]
        attempted = wins = 0
        with greedy_runner(args, spec, scheme, reference, task, seed, attempts) as runner:
            for index in range(attempts):
                if index and len(successful) >= quota:
                    break
                batch = runner.run(test_mode=True)
                attempted += 1
                won = runner.last_episode_info["success"]
                episode = pack_episode(batch, runner.t, seed=seed, index=index, won=won)
                if won:
                    wins += 1
                    if len(successful) < target:
                        episode["data"]["old_q_values"] = unroll(runner.mac, batch, runner.t + 1)[0]
                        successful.append(episode)
                else:
                    failed.append(episode)
        blocks.append(dict(seed=seed, attempts=attempted, wins=wins))
    pool = initialize_pool(dict(task=task, phase=phase, reference_checkpoint=checkpoint,
                                episodes=successful), success_rate)
    path = PreferenceHistory.phase_path(out, phase)
    History.save(path / "success.th", pool)
    History.save(path / "failure.th", dict(task=task, phase=phase, episodes=failed))
    write(path / "summary.json", dict(
        task=task, phase=phase, reference_checkpoint=checkpoint, requested_wins=target,
        stored_wins=len(successful), shortfall=target - len(successful), failed=len(failed), blocks=blocks,
    ))
    return pool


def train(protocol, seed, out):
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    started = time.time()
    logger = Logger(logging.getLogger(out.name))
    attach_legacy_metrics(logger, out)
    args = SimpleNamespace(**config(protocol, seed, out))
    stages = protocol["stages"]
    tasks = [stage["task"] for stage in stages]
    evaluation = protocol["evaluation"]
    settings = protocol["action_set"]
    method = args.method
    metrics = Metrics(out, args.algorithm, method, seed, env="lbf")
    runner = EpisodeRunner(args, logger)
    phase = episode = updates = 0
    task = tasks[0]
    initial, before, latest, results = {}, {}, {}, []

    def status(state):
        write_sequence_status(out, state, runner.t_env, phase, task, updates, episode, started)

    try:
        info = runner.get_env_info()
        args.n_agents, args.n_actions, args.state_shape = info["n_agents"], info["n_actions"], info["state_shape"]
        args.obs_shape = info["obs_shape"]
        write(out / "config.json", vars(args))
        write(out / "env_info.json", info)
        spec = episode_spec(info)
        scheme = ReplayBuffer(spec[0], spec[1], 1, 2, preprocess=spec[2]).scheme
        mac = controllers[args.mac](scheme, spec[1], args)
        runner.setup(*spec, mac)
        learner = learners[args.learner](mac, scheme, logger, args)
        continual = routing.build(protocol.get("continual_method"), args, scheme=scheme, groups=spec[1], seed=seed)
        learner.continual_method = continual
        if args.use_cuda:
            learner.cuda()
        buffer = make_replay_buffer(args, tasks, spec[0], spec[1], runner.episode_limit + 1, spec[2])

        def record_preference(row):
            row["learner_update"] = updates + 1
            append(out / f"{method}_updates.jsonl", row)
            metrics.preference(row, event="preference_update")

        preference = None
        if method != "baseline" and protocol[method]["weight"]:
            ranking = dict(protocol[method], batch_episodes=settings["batch_episodes"],
                           batch_episodes_per_task=settings["batch_episodes_per_task"])
            if method == VALUE_CLONING_METHOD:
                preference = ValueCloningPreference(ranking, np.random.default_rng(seed),
                                                    scheme, spec[1], record_preference)
            else:
                preference = RankingPreference(method, ranking, np.random.default_rng(seed),
                                               scheme, spec[1], record_preference)

        def evaluate(reference, name, label, block=evaluation):
            row = evaluation_rows(args, spec, scheme, reference, protocol, name, block, continual=continual)
            successes, outcomes, rate = row["successes"], row["outcomes"], row["success_rate"]
            if label == "reference_validation":
                append(out / "reference_validation.jsonl", dict(
                    phase=phase, task=name, t_env=runner.t_env, checkpoint=checkpoint,
                    success_rate=rate, successes=successes, episodes=len(outcomes), outcomes=outcomes,
                **{k: v for k, v in row.items() if k.startswith("macpro_")},
                    interaction_steps=sum(ep["length"] for ep in outcomes)))
                return rate
            append(out / "evaluations.jsonl", dict(
                phase=phase, task=name, trained_task=task, label=label, t_env=runner.t_env,
                training_seed=seed, **({"nominal_step": runner.t_env} if label in ("periodic", "stage_end") else {}),
                success_rate=rate, successes=successes, episodes=len(outcomes), outcomes=outcomes,
                **{k: v for k, v in row.items() if k.startswith("macpro_")},
            ))
            metrics.record("Performance", phase, name, runner.t_env, {"success_rate": rate},
                           event=label, trained_task=task, episodes=len(outcomes))
            return rate

        def evaluate_seen(reference, label):
            rates = {name: evaluate(reference, name, label) for name in tasks[:phase + 1]}
            bwt = [rates[name] - rate for name, rate in latest.items() if name != task]
            fwt = [before[name] - initial[name] for name in tasks[1:phase + 1]]
            row = dict(phase=phase, task=task, t_env=runner.t_env, success_rates=rates,
                       acc_percent=100 * mean(rates.values()), bwt_pp=100 * mean(bwt) if bwt else None,
                       fwt_pp=100 * mean(fwt) if fwt else None)
            append(out / "continual_metrics.jsonl", dict(row, label=label))
            metrics.record("Performance", phase, task, runner.t_env,
                           {key: row[key] for key in ("acc_percent", "bwt_pp", "fwt_pp")}, event=label)
            return row

        status("evaluating_initial_reference")
        reference = cpu_snapshot(mac.agent)
        initial = {name: evaluate(reference, name, "initial_reference") for name in tasks[1:]}
        interval = evaluation["interval"]
        for phase, stage in enumerate(stages):
            task = stage["task"]
            begin = runner.t_env
            end = begin + stage["steps"]
            replay_state = start_replay_task(buffer, task)
            runner.env.set_task(task)
            if continual is not None:
                def probe_runner(name, state, seed_offset):
                    return greedy_runner(args, spec, scheme, state, name,
                                         (seed + seed_offset + phase * 1009) % (2 ** 31), continual.identify_episodes)

                details = routing.start(continual, learner, task, phase, probe_runner)
                append(out / "continual_task_updates.jsonl", dict(event="start", **details))
            log_task_epsilon(runner, out, phase, task, "start")
            if preference is not None:
                preference.phase, preference.task = phase, task
            append(out / "transitions.jsonl", dict(phase=phase, task=task, start=begin, target=end,
                                                   food_position=runner.env.food_position, **replay_state))
            status("running")
            for boundary in (*range(begin + interval, end, interval), end):
                while runner.t_env < boundary:
                    with th.no_grad():
                        batch = runner.run(max_steps=boundary - runner.t_env)
                    buffer.insert_episode_batch(batch)
                    if buffer.can_sample(args.batch_size):
                        learner.train(td_sample(buffer, args.batch_size, args.device), runner.t_env,
                                      episode, preference=preference)
                        updates += 1
                        if replay_state:
                            log_first_replay_batch(buffer, append, out, phase, task, runner.t_env)
                            replay_state = {}
                    routing.observe(continual, learner, batch, runner.t_env, append, out)
                    episode += 1
                    if episode % 25 == 0:
                        status("running")
                if boundary < end:
                    evaluate_seen(cpu_snapshot(mac.agent), "periodic")

            log_task_epsilon(runner, out, phase, task, "end")
            checkpoint_dir = out / "models" / f"phase{phase:04d}_{runner.t_env}"
            if continual is not None:
                details = continual.on_task_end(learner, task, phase, buffer)
                append(out / "continual_task_updates.jsonl", dict(event="end", **details))
            save_models(learner, checkpoint_dir)
            checkpoint = str(checkpoint_dir.relative_to(out) / "agent.th")
            reference = cpu_snapshot(mac.agent)
            result = evaluate_seen(reference, "stage_end")
            rates = result["success_rates"]
            latest[task] = rates[task]
            results.append(dict(result, start=begin, checkpoint=checkpoint, updates=updates))
            if phase + 1 < len(stages):
                next_task = tasks[phase + 1]
                before[next_task] = evaluate(reference, next_task, "next_unseen")
            write(out / "retention.json", dict(stages=results, initial_reference=initial,
                                               before_first_training=before))

            if preference is not None:
                status("collecting_memory")
                if method == VALUE_CLONING_METHOD:
                    preference.history[phase] = collect_memory(
                        args, spec, scheme, reference, task, phase, checkpoint, rates[task], settings, out,
                        mac=mac, buffer=buffer,
                    )
                else:
                    validation = protocol["reference_validation"]
                    scores = {name: evaluate(reference, name, "reference_validation", validation)
                              for name in rates}
                    for pool_phase, pool in preference.history.items():
                        update = update_pool(mac, pool, scheme, spec[1], phase, scores[pool["task"]],
                                             checkpoint, chunk_size=settings["batch_episodes"], comparison=validation["comparison"])
                        if update["gate_passed"]:
                            History.save(PreferenceHistory.phase_path(out, pool_phase) / "success.th", pool)
                        append(out / f"{method}_q_updates.jsonl", update)
                    preference.history[phase] = collect_memory(
                        args, spec, scheme, reference, task, phase, checkpoint, scores[task], settings, out,
                        mac=mac, buffer=buffer,
                    )
        status("completed")
    except Exception:
        status("failed")
        raise
    finally:
        runner.close_env()


def evaluate_final(run, protocol, out, episodes):
    """Evaluate a completed LBF run on a held-out fixed seed block."""
    run, out = Path(run), Path(out)
    status = json.loads((run / "status.json").read_text())
    retention = json.loads((run / "retention.json").read_text())["stages"]
    stages = protocol["stages"]
    if status.get("status") != "completed" or len(retention) != len(stages):
        raise ValueError("LBF final evaluation requires a completed full sequence")
    if [row["task"] for row in retention] != [stage["task"] for stage in stages]:
        raise ValueError("LBF retention matrix differs from the resolved protocol")
    protocol = dict(protocol)
    protocol.setdefault("final_evaluation", dict(seeds=[98101, 98102, 98103, 98104],
                                                  episodes_per_seed=32, task_seed_stride=100))
    validated = evaluation_policy(protocol, protocol["evaluation"], stages)
    settings = validated["final_evaluation"]
    if episodes is None:
        episodes = len(settings["seeds"]) * settings["episodes_per_seed"]
    if episodes <= 0:
        raise ValueError("LBF final evaluation needs a positive episode count")
    saved = json.loads((run / "config.json").read_text())
    info = json.loads((run / "env_info.json").read_text())
    args = SimpleNamespace(**saved)
    args.obs_shape = info["obs_shape"]
    args.device, args.use_cuda = "cpu", False
    spec = episode_spec(info)
    scheme = ReplayBuffer(spec[0], spec[1], 1, 2, preprocess=spec[2]).scheme
    checkpoint = run / retention[-1]["checkpoint"]
    reference = th.load(checkpoint, map_location="cpu")
    tasks = list(dict.fromkeys(stage["task"] for stage in stages))
    continual = routing.restore(protocol, args, checkpoint.parent)
    rows = [evaluation_rows(args, spec, scheme, reference, protocol, task, settings, episodes, continual)
            for task in tasks]
    write(out / "result.json", dict(checkpoint=str(checkpoint), metric="success_rate",
                                   episodes_per_task=episodes, evaluation_settings=settings,
                                   acc_percent=100 * mean(row["success_rate"] for row in rows),
                                   tasks={row["task"]: row for row in rows}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int)
    mode.add_argument("--evaluate-run", type=Path)
    parser.add_argument("--episodes", type=int)
    args = parser.parse_args()
    out = Path(os.environ["MARL_RUN_DIR"])
    protocol = json.loads(Path(os.environ["MARL_PROTOCOL"]).read_text())
    th.set_num_threads(1)
    logging.basicConfig(level=logging.INFO)
    if args.evaluate_run is not None:
        evaluate_final(args.evaluate_run, protocol, out, args.episodes)
    else:
        if args.episodes is not None:
            parser.error("--episodes is for independent evaluation only")
        train(protocol, args.seed, out)


if __name__ == "__main__":
    main()

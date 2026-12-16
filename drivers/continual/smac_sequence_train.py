"""VDN continual learning on original SMAC with variable team sizes."""
import argparse
import shutil
import copy
import json
import logging
import os
import random
import traceback
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch as th

import train as base
from common.runtime import rng_state, restore_rng
from common.checkpoints import restore_networks_and_optimizer, parameter_hash
from smac_sequence_environment import SequenceSMAC
import smac_sequence_maps
import sc2_runtime
from continual_methods import build as build_continual_method
from continual_methods.base import scalar_diagnostics
from smac_sequence_replay import SMACSequenceReplay
from smac_sequence_metrics import retention_row
from smac_sequence_protocol import IGAPR_METHOD, PREFERENCE_METHODS
from common.checkpoints import cpu_snapshot, save_models
from common.evaluation import record_seen_tasks
from common.metrics import Metrics, record_evaluation
from common.prefix_spec import baseline_config
from common.records import append, attach_legacy_metrics, write
from common.runtime import episode_spec, log_task_epsilon, td_sample
from drivers.continual.memory import History, PreferenceHistory
from drivers.continual.memory.episodes import pack_episode
from drivers.continual.memory.cpr_simple import initialize_pool, update_pool
from learners.ranking_preference import RankingPreference

os.environ["SC2PATH"] = str(sc2_runtime.resolve_sc2path())
base.environments["smac_sequence"] = SequenceSMAC
ROOT = base.ROOT


def config(protocol, seed, out):
    cfg = baseline_config(ROOT, protocol["algorithm"])
    use_cuda = th.cuda.is_available()
    cfg.update(env="smac_sequence", seed=seed, use_cuda=use_cuda,
               device="cuda:0" if use_cuda else "cpu", local_results_path=str(out),
               algorithm=protocol["algorithm"], method=protocol["method"],
               t_max=sum(stage["steps"] for stage in protocol["stages"]),
               epsilon_on_switch=protocol["epsilon_on_switch"],
               replay_on_switch=protocol["replay_on_switch"],
               buffer_size=protocol["buffer_size"],
               action_set=protocol["action_set"])
    if protocol.get("continual_method"):
        cfg["continual_method"] = protocol["continual_method"]
    if protocol["method"] in PREFERENCE_METHODS:
        cfg[protocol["method"]] = protocol[protocol["method"]]
    # The SMACSequence suites build their environment explicitly per task; never reuse
    # the SMACv2 generated-team env_args from the shared preset file.
    cfg["env_args"] = {}
    cfg["architecture"] = protocol.get("architecture", "padding")
    if cfg["architecture"] == "pia":
        cfg.update(agent="pia", obs_agent_id=False, obs_last_action=True)
    if cfg["mixer"] == "qmix":
        cfg["population_mixer"] = True
    return cfg


def task_env_args(args, protocol, task, seed):
    info = smac_sequence_maps.map_info(task)
    sizes = protocol["sizes"]
    env_args = dict(smac_sequence_maps.SMAC_ENV_ARGS)
    env_args.update(map_name=task, seed=seed,
                    architecture=protocol.get("architecture", "padding"),
                    entity_state=protocol.get("algorithm") == "qmix",
                    max_agents=sizes["max_agents"], max_enemies=sizes["max_enemies"],
                    episode_limit=info["limit"],
                    game_version=protocol.get("sc2_game_version", "4.10"))
    return env_args


def augmented_scheme(spec):
    scheme, groups, preprocess = spec
    return base.ReplayBuffer(scheme, groups, 1, 2, preprocess=preprocess).scheme


def task_layout(info):
    layout = dict(info["action_layout"])
    if layout["n_actions"] != info["n_actions"] or layout["obs_shape"] != info["obs_shape"]:
        raise ValueError("environment action_layout disagrees with the reported env info")
    return layout


@contextmanager
def isolated_rollouts():
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with th.random.fork_rng(devices=[]):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def runtime_report(protocol):
    """Resolved SC2 runtime, map files and final parameter table for one run."""
    report = sc2_runtime.runtime_report(names=protocol["tasks"])
    report["parameters"] = smac_sequence_maps.parameter_table(protocol["tasks"])
    report["groups"] = dict((group, list(tasks)) for group, tasks in smac_sequence_maps.SEQUENCES.items())
    return report


def log_runtime(protocol):
    """Print the SC2 path and map directory actually used (and any missing maps)."""
    report = runtime_report(protocol)
    print(f"[smac_sequence] SC2PATH:     {report['sc2path']}")
    print(f"[smac_sequence] SMAC maps:   {report['maps_dir']}")
    if report["missing"]:
        print(f"[smac_sequence] missing maps: {', '.join(report['missing'])} "
              "(run: python scripts/install_smac_sequence_maps.py --apply)")
    for row in report["parameters"]:
        print(f"[smac_sequence] {row['task']}: {row['n_agents']}v{row['n_enemies']} "
              f"episode_limit={row['episode_limit']} ({row['limit_source']})")
    return report


def build_units(args, protocol, logger):
    """Create one environment + runner + scheme per task, sharing the Agent."""
    units = {}
    for task in protocol["tasks"]:
        task_args = copy.deepcopy(args)
        task_args.env_args = task_env_args(args, protocol, task, args.seed)
        runner = base.EpisodeRunner(task_args, logger)
        info = runner.get_env_info()
        layout = task_layout(info)
        info = {key: info[key] for key in ("n_agents", "n_actions", "obs_shape", "state_shape",
                                           "episode_limit")}
        scheme, groups, preprocess = spec = episode_spec(info)
        units[task] = dict(args=task_args, runner=runner, info=info, layout=layout, spec=spec,
                           scheme=scheme, groups=groups, preprocess=preprocess,
                           augmented=augmented_scheme(spec))
    if getattr(args, "architecture", "padding") == "pia":
        return units
    # Only the padded widths must agree; roster rows and the global
    # state size stay per task.
    def signature(unit):
        layout = unit["layout"]
        return dict(obs_shape=layout["obs_shape"], n_actions=layout["n_actions"],
                    blocks={key: value for key, value in layout["obs_blocks"].items()
                            if key not in ("enemy_rows", "ally_rows")})

    signatures = {task: signature(unit) for task, unit in units.items()}
    if len({json.dumps(value, sort_keys=True) for value in signatures.values()}) != 1:
        raise ValueError(f"task layouts inside one SMACSequence group are not padded to one width: {signatures}")
    return units


def make_task_buffer(unit, capacity):
    return base.ReplayBuffer(unit["scheme"], unit["groups"], capacity,
                             unit["info"]["episode_limit"] + 1,
                             preprocess=unit["preprocess"], device="cpu")


def unit_mac(args, unit, agent_state=None):
    mac = base.controllers[args.mac](unit["augmented"], unit["groups"], args)
    if agent_state is not None:
        mac.agent.load_state_dict(agent_state)
        mac.agent.eval()
    return mac


def evaluate_task(args, unit, agent_state, seed, episodes):
    """Greedy evaluation of one historical task on its own map and action mask."""
    eval_args = copy.deepcopy(unit["args"])
    eval_args.device, eval_args.use_cuda, eval_args.seed = "cpu", False, seed
    eval_args.env_args = dict(unit["args"].env_args, seed=seed)
    random.seed(seed)
    np.random.seed(seed)
    th.random.default_generator.manual_seed(seed)
    runner = base.EpisodeRunner(eval_args, base.Logger(logging.getLogger("smac_sequence_eval")))
    mac = unit_mac(eval_args, unit, agent_state)
    runner.setup(unit["scheme"], unit["groups"], unit["preprocess"], mac)
    rows = []
    try:
        with th.no_grad():
            for index in range(episodes):
                runner.run(test_mode=True)
                rows.append(dict(seed=seed, index=index, length=runner.t,
                                 won=bool(runner.last_episode_info.get("battle_won", False))))
    finally:
        runner.close_env()
    return rows


def evaluation_rows(args, protocol, unit, agent_state, task, episodes=None):
    settings = protocol["evaluation"]
    seeds = settings["seeds"]
    offset = protocol["tasks"].index(task) * settings["task_seed_stride"]
    rows = []
    remaining = episodes
    with isolated_rollouts():
        for index, seed in enumerate(seeds):
            count = settings["episodes_per_seed"]
            if remaining is not None:
                blocks = len(seeds) - index
                count = (remaining + blocks - 1) // blocks
                remaining -= count
            if count:
                rows.extend(evaluate_task(args, unit, agent_state, seed + offset, count))
    wins = sum(row["won"] for row in rows)
    return dict(task=task, wins=wins, episodes=len(rows), win_rate=wins / len(rows), outcomes=rows)


@contextmanager
def greedy_rollouts(args, unit, agent_state, seed, q_steps=None):
    """Greedy rollouts with the online Agent; optionally capture raw Q values."""
    eval_args = copy.deepcopy(unit["args"])
    eval_args.device, eval_args.use_cuda, eval_args.seed = "cpu", False, seed
    eval_args.env_args = dict(unit["args"].env_args, seed=seed)
    random.seed(seed)
    np.random.seed(seed)
    th.random.default_generator.manual_seed(seed)
    runner = base.EpisodeRunner(eval_args, base.Logger(logging.getLogger("smac_sequence_memory")))
    mac = unit_mac(eval_args, unit, agent_state)
    runner.setup(unit["scheme"], unit["groups"], unit["preprocess"], mac)
    hook = None
    if q_steps is not None:
        def capture_q(_agent, _inputs, output):
            q, _ = output
            q_steps.append(q.detach().to(dtype=th.float32))

        hook = mac.agent.register_forward_hook(capture_q)
    try:
        with th.no_grad():
            yield runner
    finally:
        if hook is not None:
            hook.remove()
        runner.close_env()


def collect_memory(args, protocol, unit, agent_state, checkpoint, preferences, out):
    """Store winning trajectories of the finished task together with their Q values."""
    settings = protocol["action_set"]
    successful, failed, blocks = [], [], []
    target = settings["success_episodes"]
    offsets = settings["seed_offsets"]
    q_steps = []
    start = perf_counter()
    with isolated_rollouts():
        for block, offset in enumerate(offsets):
            seed = (args.seed + offset) % 2 ** 31
            quota = (target * (block + 1) + len(offsets) - 1) // len(offsets)
            wins = attempts = 0
            with greedy_rollouts(args, unit, agent_state, seed, q_steps=q_steps) as runner:
                for index in range(settings["attempts_per_seed"]):
                    if index and len(successful) >= quota:
                        break
                    q_steps.clear()
                    batch = runner.run(test_mode=True)
                    won = bool(runner.last_episode_info.get("battle_won", False))
                    episode = pack_episode(batch, runner.t, seed=seed, index=index, won=won)
                    attempts += 1
                    if not won:
                        failed.append(episode)
                        continue
                    wins += 1
                    if len(successful) >= target:
                        continue
                    old_q = th.stack(q_steps)
                    if old_q.shape != episode["data"]["avail_actions"].shape:
                        raise ValueError("collected Q values do not align with the stored episode")
                    episode["data"]["old_q_values"] = old_q
                    successful.append(episode)
            blocks.append(dict(seed=seed, attempts=attempts, wins=wins))
    task = unit["layout"]["map_name"]
    path = PreferenceHistory.phase_path(out, preferences.phase)
    path.mkdir(parents=True, exist_ok=False)
    checkpoint_path = str(checkpoint.relative_to(out) / "agent.th")
    pool = dict(task=task, phase=preferences.phase, layout=unit["layout"],
                reference_checkpoint=checkpoint_path, episodes=successful)
    History.save(path / "success.th", pool)
    History.save(path / "failure.th", dict(task=task, phase=preferences.phase, episodes=failed))
    write(path / "summary.json", dict(
        task=task, phase=preferences.phase, reference_checkpoint=checkpoint_path,
        requested_wins=target, stored_wins=len(successful), shortfall=target - len(successful),
        failed=len(failed), blocks=blocks, collection_seconds=perf_counter() - start,
        layout=unit["layout"]))
    return pool


def setup_training(args, protocol, logger):
    """One environment/runner/scheme per task, one shared Agent and learner."""
    units = build_units(args, protocol, logger)
    first = units[protocol["tasks"][0]]
    mac = unit_mac(args, first)
    for unit in units.values():
        unit["runner"].setup(unit["scheme"], unit["groups"], unit["preprocess"], mac)
    learner = base.learners[args.learner](mac, first["augmented"], logger, args)
    # No activation instrumentation in this driver (same as the IGAPR driver).
    for network in (mac.agent, learner.target_mac.agent):
        for module in network.modules():
            module._forward_hooks.clear()
    if args.use_cuda:
        learner.cuda()
    return units, mac, learner


def apply_protocol_args(args, protocol):
    """Group maxima for the legacy interface. PIA reads the actual batch sizes."""
    args.n_agents = protocol["sizes"]["max_agents"]
    args.agent_id_dim = protocol["sizes"]["max_agents"]
    args.n_actions = protocol["sizes"]["n_actions"]
    # Each batch supplies its actual roster; these maxima are for legacy padding.
    return args


def train_sequence(protocol, seed, out):
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    th.set_num_threads(1)
    started = perf_counter()
    args = apply_protocol_args(SimpleNamespace(**config(protocol, seed, out)), protocol)
    logger = base.Logger(logging.getLogger(out.name))
    attach_legacy_metrics(logger, out)
    metrics = Metrics(out, args.algorithm, args.method, seed)
    preferences = None
    phase = episode = updates = 0
    t_env = 0
    units = {}
    try:
        runtime = log_runtime(protocol)
        write(out / "config.json", vars(args))
        write(out / "runtime.json", runtime)
        units, mac, learner = setup_training(args, protocol, logger)
        continual = build_continual_method(protocol.get("continual_method"), args, seed=seed)
        learner.continual_method = continual
        if continual is not None and continual.name == "agem":
            continual.task_layouts = {
                task: (unit["augmented"], unit["groups"]) for task, unit in units.items()}
        replay = SMACSequenceReplay(args.buffer_size) if args.replay_on_switch == "er" else None
        write(out / "env_info.json", dict(
            sizes=protocol["sizes"],
            parameters={row["task"]: row for row in runtime["parameters"]},
            sc2path=runtime["sc2path"], maps_dir=runtime["maps_dir"],
            tasks={task: dict(unit["info"], action_layout=unit["layout"]) for task, unit in units.items()}))

        update_log = None
        if args.method in PREFERENCE_METHODS and protocol[args.method]["weight"]:
            update_log = args.method

            def record_preference(row):
                row["learner_update"] = updates + 1
                counts = {}
                for historical in row["historical_tasks"]:
                    for key, value in historical["effective_k_histogram"].items():
                        counts[key] = counts.get(key, 0) + value
                row["effective_k_histogram"] = counts
                append(out / f"{update_log}_updates.jsonl", row)
                metrics.preference(row, event="preference_update")

            settings = dict(protocol[args.method],
                            batch_episodes=protocol["action_set"]["batch_episodes"])
            if args.method == IGAPR_METHOD:
                settings["batch_episodes_per_task"] = protocol["action_set"]["batch_episodes_per_task"]
            first_unit = units[protocol["tasks"][0]]
            preferences = RankingPreference(args.method, settings, np.random.default_rng(seed),
                                            first_unit["augmented"], first_unit["groups"],
                                            record_preference)

        def status(state, **extra):
            write(out / "status.json", dict(status=state, phase=phase, t_env=t_env,
                                            episode=episode, updates=updates,
                                            elapsed_seconds=perf_counter() - started, **extra))

        def agent_snapshot():
            return cpu_snapshot(mac.agent)

        def evaluate(reference_state, task, label, **location):
            row = evaluation_rows(args, protocol, units[task], reference_state, task)
            record_evaluation(out, metrics, dict(phase=phase, label=label, t_env=t_env, **row, **location))
            append(out / "task_evaluations.jsonl",
                   dict(phase=phase, label=label, t_env=t_env, task=task, **location, wins=row["wins"],
                        episodes=row["episodes"], win_rate=row["win_rate"]))
            return row["win_rate"]

        status("running")
        initial, before, latest, results = {}, {}, {}, []
        parent = protocol.get("fork_from")
        if parent:
            source = Path(parent)
            state = History.load(source / "fork.th")
            restore_networks_and_optimizer(learner, state)
            learner.last_target_update_episode = state["target_episode"]
            learner.log_stats_t = state["log_stats_t"]
            mac.action_selector.epsilon = state["epsilon"]
            episode, updates, t_env = state["counters"]
            initial, before, latest, results = state["records"]
            for name in ("task_evaluations.jsonl", "transitions.jsonl", "models"):
                if (source / name).is_dir():
                    shutil.copytree(source / name, out / name, dirs_exist_ok=True)
                else:
                    shutil.copy2(source / name, out / name)
            if preferences is not None:
                pool = History.load(PreferenceHistory.phase_path(source, 0) / "success.th")
                preferences.history[0] = pool
                preferences.rng.bit_generator.state = state["preference_rng"]
                History.save(PreferenceHistory.phase_path(out, 0) / "success.th", pool)
            write(out / "parent.json", dict(parent=parent, original=state["model_hash"],
                                            restored=parameter_hash(learner)))
            restore_rng(state["rng"])
            del state
        else:
            reference = agent_snapshot()
            for task in protocol["tasks"][1:]:
                initial[task] = evaluate(reference, task, "initial_reference")

        for phase, stage in enumerate(protocol["stages"]):
            if parent and phase == 0:
                continue
            task = stage["task"]
            unit = units[task]
            runner = unit["runner"]
            runner.t_env = t_env
            if replay is not None:
                replay.start()
            capacity = args.buffer_size if replay is None else replay.current_capacity
            buffer = make_task_buffer(unit, capacity)
            batch_size = args.batch_size if replay is None else replay.current_count(args.batch_size)
            if continual is not None:
                details = continual.on_task_start(learner, task, phase)
                append(out / "continual_task_updates.jsonl", dict(event="start", **details))
            record_replay = replay is not None
            begin = t_env
            end = begin + stage["steps"]
            if preferences is not None:
                preferences.phase, preferences.task = phase, task
            log_task_epsilon(runner, out, phase, task, "start")
            append(out / "transitions.jsonl", dict(
                phase=phase, task=task, start=begin, target=end,
                n_agents=unit["info"]["n_agents"], n_enemies=unit["layout"]["n_enemies"],
                n_actions=unit["info"]["n_actions"], episode_limit=unit["info"]["episode_limit"],
                env_seed=unit["args"].env_args["seed"], replay_mode=args.replay_on_switch))
            nominal_start = sum(item["steps"] for item in protocol["stages"][:phase])
            curve = dict(trained_task=task, training_seed=seed, nominal_step=nominal_start)
            evaluate(agent_snapshot(), task, "phase_start", **curve)
            interval = protocol["evaluation"]["interval"]
            next_eval = begin + interval if interval else None
            while t_env < end:
                with th.no_grad():
                    batch = runner.run()
                buffer.insert_episode_batch(batch)
                t_env = runner.t_env
                if buffer.can_sample(batch_size):
                    sample = td_sample(buffer, batch_size, args.device)
                    replay_terms = None
                    if replay is not None:
                        replay_terms, counts = replay.reference_terms(learner, task, args.batch_size)
                        if record_replay:
                            append(out / "replay_samples.jsonl", dict(
                                phase=phase, task=task, t_env=t_env, mode="er",
                                sampled_task_episodes=counts))
                            record_replay = False
                    learner.train(sample, t_env, episode, preference=preferences,
                                  replay_td_terms=replay_terms)
                    updates += 1
                    if continual is not None:
                        append(out / "continual_method_updates.jsonl", dict(
                            t_env=t_env, update=updates, **scalar_diagnostics(learner.continual_last_stats)))
                    del sample, replay_terms
                episode += 1
                if episode % 25 == 0:
                    status("running")
                if t_env >= end:
                    break
                if next_eval is not None and t_env >= next_eval:
                    reference = agent_snapshot()
                    curve["nominal_step"] = nominal_start + ((t_env - begin) // interval) * interval
                    evaluate(reference, task, "periodic", **curve)
                    record_seen_tasks(protocol["tasks"][:phase],
                                      lambda old: evaluate(reference, old, "periodic_seen", **curve),
                                      exclude=task)
                    while next_eval <= t_env:
                        next_eval += interval
            log_task_epsilon(runner, out, phase, task, "end")
            if continual is not None:
                details = continual.on_task_end(learner, task, phase, buffer)
                append(out / "continual_task_updates.jsonl", dict(event="end", **details))
            checkpoint = out / "models" / f"phase{phase:04d}_{t_env}"
            save_models(learner, checkpoint)
            status("evaluating", checkpoint=str(checkpoint.relative_to(out)))
            reference = agent_snapshot()
            curve["nominal_step"] = nominal_start + stage["steps"]
            row = {seen: evaluate(reference, seen, "stage_end", **curve)
                   for seen in protocol["tasks"][:phase + 1]}
            results_row, latest = retention_row(
                phase=phase, task=task, start=begin, t_env=t_env, win_rates=row,
                latest=latest, before=before, initial=initial,
                extra=dict(n_agents=unit["info"]["n_agents"],
                           n_actions=unit["info"]["n_actions"],
                           episode_limit=unit["info"]["episode_limit"],
                           checkpoint=str(checkpoint.relative_to(out))))
            results.append(results_row)
            metrics.retention(phase, task, t_env, results[-1])
            if phase + 1 < len(protocol["stages"]):
                next_task = protocol["stages"][phase + 1]["task"]
                if next_task not in row:
                    before[next_task] = evaluate(reference, next_task, "next_unseen")
            write(out / "retention.json", dict(stages=results, initial_reference=initial,
                                               before_first_training=before))
            if replay is not None and phase + 1 < len(protocol["stages"]):
                replay.finish(task, buffer)
            del buffer
            if preferences is not None:
                preferences.phase, preferences.task = phase, task
                status("collecting_memory")
                pool = collect_memory(args, protocol, unit, reference, checkpoint, preferences, out)
                preferences.history[phase] = pool
                if args.method == IGAPR_METHOD:
                    validation = protocol.get("pear_validation")
                    scores = row
                    if validation:
                        scores = {}
                        for seen in row:
                            result = evaluation_rows(args, dict(protocol, evaluation=validation),
                                                     units[seen], reference, seen)
                            scores[seen] = result["win_rate"]
                            append(out / "validation.jsonl", dict(phase=phase, **result))
                    initialize_pool(pool, scores[task])
                    History.save(PreferenceHistory.phase_path(out, phase) / "success.th", pool)
                    for pool_phase, historical_pool in preferences.history.items():
                        if pool_phase == phase:
                            continue
                        old_task = historical_pool["task"]
                        old_unit = units[old_task]
                        update = update_pool(
                            mac, historical_pool, old_unit["augmented"], old_unit["groups"],
                            phase, scores[old_task], pool["reference_checkpoint"], allow_ties=bool(validation),
                            chunk_size=protocol["action_set"]["batch_episodes"])
                        if update["gate_passed"]:
                            History.save(PreferenceHistory.phase_path(out, pool_phase) / "success.th",
                                         historical_pool)
                        append(out / f"{args.method}_q_updates.jsonl", update)
            if protocol.get("prefix_only"):
                History.save(out / "fork.th", dict(
                    agent=mac.agent.state_dict(), target_agent=learner.target_mac.agent.state_dict(),
                    mixer=learner.mixer.state_dict(), target_mixer=learner.target_mixer.state_dict(),
                    optimizer=learner.optimiser.state_dict(), target_episode=learner.last_target_update_episode,
                    log_stats_t=learner.log_stats_t, epsilon=mac.action_selector.epsilon,
                    counters=(episode, updates, t_env), records=(initial, before, latest, results),
                    rng=rng_state(), preference_rng=preferences.rng.bit_generator.state,
                    model_hash=parameter_hash(learner)))
                break
            status("running")
        write(out / "retention.json", dict(stages=results, initial_reference=initial,
                                           before_first_training=before))
        status("completed", finished_seconds=perf_counter() - started)
    except BaseException:
        write(out / "status.json", dict(status="failed", t_env=t_env, phase=phase,
                                        episode=episode, updates=updates,
                                        error=traceback.format_exc()))
        raise
    finally:
        for unit in units.values():
            unit["runner"].close_env()


def evaluate_final(run, protocol, out, episodes):
    seed = json.loads((run / "config.json").read_text())["seed"]
    args = apply_protocol_args(SimpleNamespace(**config(protocol, seed, out)), protocol)
    th.set_num_threads(1)
    if protocol.get("final_seeds"):
        protocol["evaluation"]["seeds"] = protocol["final_seeds"]
    retention = json.loads((run / "retention.json").read_text())["stages"]
    checkpoint = run / retention[-1]["checkpoint"]
    state = th.load(checkpoint / "agent.th", map_location="cpu")
    units = build_units(args, protocol, base.Logger(logging.getLogger("smac_sequence_final")))
    try:
        rows = [evaluation_rows(args, protocol, units[task], state, task, episodes)
                for task in protocol["tasks"]]
    finally:
        for unit in units.values():
            unit["runner"].close_env()
    write(out / "result.json", dict(checkpoint=str(checkpoint), episodes_per_task=episodes,
                                   tasks={row["task"]: row for row in rows}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int)
    mode.add_argument("--evaluate-run", type=Path)
    parser.add_argument("--episodes", type=int)
    options = parser.parse_args()
    out = Path(os.environ["MARL_RUN_DIR"])
    protocol = dict(base.PROTOCOL)
    # The launcher validates the file and writes the resolved protocol here.
    required = ("algorithm", "method", "tasks", "stages", "sizes", "evaluation",
                "action_set", "epsilon_on_switch", "replay_on_switch", "buffer_size")
    missing = [key for key in required if key not in protocol]
    if protocol.get("method") in PREFERENCE_METHODS and protocol["method"] not in protocol:
        missing.append(protocol["method"])
    if missing:
        raise SystemExit(f"protocol is not a launcher-resolved smac_sequence protocol: missing {missing}")
    logging.basicConfig(level=logging.INFO)
    if options.evaluate_run is not None:
        if not options.episodes or options.episodes < 1:
            parser.error("independent evaluation requires positive --episodes")
        evaluate_final(options.evaluate_run, protocol, out, options.episodes)
    else:
        train_sequence(protocol, options.seed, out)


if __name__ == "__main__":
    main()

"""VDN and QMIX continual learning on SMAC and SMACv2 with variable team sizes."""
import argparse
import copy
import json
import logging
import os
import shutil
import random
import traceback
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch as th
from continual_methods import routing

import train as base
from drivers.continual.memory.collection import collect_from_buffer, collect_wins, store_reference_q
import smac_sequence_maps
import sc2_runtime
from continual_methods import build as build_continual_method
from continual_methods.base import scalar_diagnostics
from smac_sequence_replay import SMACSequenceReplay
from smac_sequence_metrics import retention_row
from smac_sequence_protocol import GENERATED, IGAPR_METHOD, PREFERENCE_METHODS, roster
from common.pear import task_block, validate_episode_selection
from common.runtime import rng_state, restore_rng
from common.checkpoints import restore_networks_and_optimizer, parameter_hash
from common.checkpoints import cpu_snapshot, restore_eval_agent, save_models
from common.evaluation import (
    greedy_inference,
    isolated_rollouts,
    record_seen_tasks,
    rollout_summary,
    seed_blocks,
)
from common.metrics import Metrics, record_evaluation
from common.prefix_spec import baseline_config
from common.records import append, attach_legacy_metrics, log_preference, log_validation, write
from common.runtime import enter_stage, episode_spec, log_task_epsilon, stage_bounds, td_sample
from drivers.continual.memory import History, PreferenceHistory
from drivers.continual.memory.cpr_simple import initialize_pool, initialize_validation, refresh_history
from learners.ranking_preference import RankingPreference
from learners.value_cloning import METHOD as VALUE_CLONING_METHOD, ValueCloningPreference

# PySC2 rejects duplicate registrations when both map packages are imported.
if base.PROTOCOL.get("group") in GENERATED:
    from variable_protoss import VariableProtoss
    os.environ["SC2PATH"] = str(sc2_runtime.CONTINUAL_SC2PATH)
    base.environments["variable_protoss"] = VariableProtoss
else:
    from smac_sequence_environment import SequenceSMAC
    os.environ["SC2PATH"] = str(sc2_runtime.SEQUENCE_SC2PATH)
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
               er_history_episodes_per_task=protocol.get("er_history_episodes_per_task"),
               buffer_size=protocol["buffer_size"],
               action_set=protocol["action_set"])
    if protocol.get("continual_method"):
        cfg["continual_method"] = protocol["continual_method"]
    if protocol["method"] in PREFERENCE_METHODS:
        cfg[protocol["method"]] = protocol[protocol["method"]]
    # Only generated SMACv2 teams use the Protoss preset.
    if protocol["group"] in GENERATED:
        cfg.update(env="variable_protoss")
    else:
        cfg["env_args"] = {}
    cfg["architecture"] = protocol.get("architecture", "padding")
    if cfg["architecture"] == "pin":
        cfg.update(agent=cfg["architecture"], obs_agent_id=False, obs_last_action=True)
    if cfg["architecture"] == "pin":
        width = {"marines": 5, "sz": 8}.get(protocol["group"], 9)
        cfg.update(pin_entity_width=width, pin_own_width=11 if protocol["group"] in GENERATED else width)
        cfg["pin_pre_gru_layers"] = protocol.get("pin_pre_gru_layers", 3)
        cfg["pin_minimal"] = protocol.get("pin_minimal", False)
    if cfg["mixer"] == "qmix_macpro_attn":
        # Native ally features: four base fields plus shield and unit bits.
        cfg["macpro_ally_width"] = {"marines": 4, "sz": 7}.get(protocol["group"], 8)
    return cfg


def task_env_args(args, protocol, task, seed):
    if protocol["group"] in GENERATED:
        env = copy.deepcopy(args.env_args)
        sides = roster(protocol, task)
        env["capability_config"].update(n_units=sum(sides["ally"]), n_enemies=sum(sides["enemy"]))
        env.update(seed=seed, game_version=protocol.get("sc2_game_version", "4.10"),
                   task=task, sizes=protocol["sizes"], architecture=args.architecture,
                   rosters={task: sides})
        return env
    info = smac_sequence_maps.map_info(task)
    sizes = protocol["sizes"]
    env_args = dict(smac_sequence_maps.SMAC_ENV_ARGS)
    env_args.update(map_name=task, seed=seed,
                    architecture=protocol.get("architecture", "padding"),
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


def runtime_report(protocol):
    """Resolved SC2 runtime, map files and final parameter table for one run."""
    if protocol["group"] in GENERATED:
        from smacv2.env.starcraft2.maps.smac_maps import map_param_registry
        info = map_param_registry["10gen_protoss"]
        report = sc2_runtime.runtime_report([info["map_name"]], sc2_runtime.CONTINUAL_SC2PATH)
        report["parameters"] = [
            dict(task=t, n_agents=sum(roster(protocol, t)["ally"]),
                 n_enemies=sum(roster(protocol, t)["enemy"]), team=team,
                 episode_limit=info["limit"], limit_source="smacv2_registry")
            for t, team in protocol["teams"].items()]
        return report
    report = sc2_runtime.runtime_report(names=protocol["tasks"], sc2path=sc2_runtime.SEQUENCE_SC2PATH)
    report["parameters"] = smac_sequence_maps.parameter_table(protocol["tasks"])
    report["groups"] = dict((group, list(tasks)) for group, tasks in smac_sequence_maps.SEQUENCES.items())
    return report


def log_runtime(protocol):
    """Print the SC2 path and map directory actually used (and any missing maps)."""
    report = runtime_report(protocol)
    print(f"[smac_sequence] SC2PATH:     {report['sc2path']}")
    print(f"[smac_sequence] SMAC maps:   {report['maps_dir']}")
    if report["missing"]:
        print(f"[smac_sequence] missing maps: {report['missing']}")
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
    if getattr(args, "architecture", "padding") == "pin":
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
        restore_eval_agent(mac.agent, agent_state)
    return mac


def evaluate_task(args, unit, agent_state, seed, episodes, continual=None, heads=None):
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
    if heads:
        continual.wrap_eval_mac(mac, heads)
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


def evaluation_rows(args, protocol, unit, agent_state, task, episodes=None, continual=None):
    def probe(name, state, seed_offset):
        return greedy_rollouts(args, unit, state, (args.seed + seed_offset) % (2 ** 31))

    heads, meta = routing.route(continual, agent_state, task, probe)
    settings = task_block(protocol, task, protocol["evaluation"])
    rows = []
    with isolated_rollouts():
        for seed, count in seed_blocks(settings, episodes):
            rows.extend(evaluate_task(args, unit, agent_state, seed, count, continual, heads))
    return dict(rollout_summary(task, rows), **meta)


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
    try:
        with greedy_inference(mac.agent, q_steps):
            yield runner
    finally:
        runner.close_env()


def _resolved_action_set(method, settings):
    default_selection = "td_top_return" if method in (IGAPR_METHOD, VALUE_CLONING_METHOD) else "win_only"
    return validate_episode_selection(settings, default_selection=default_selection)


def collect_memory(args, protocol, unit, agent_state, checkpoint, preferences, out, *, mac=None, buffer=None):
    """Store reference trajectories of the finished task together with their Q values."""
    settings = _resolved_action_set(args.method, protocol["action_set"])
    task = unit["layout"]["map_name"]
    checkpoint_path = str(checkpoint.relative_to(out) / "agent.th")
    if settings["episode_selection"] == "td_top_return":
        if mac is None or buffer is None:
            raise ValueError("td_top_return memory collection requires mac and stage-end TD buffer")
        return collect_from_buffer(
            mac, unit["augmented"], unit["groups"], buffer, task, preferences.phase,
            checkpoint_path, settings, out, layout=unit["layout"],
        )
    target = settings["success_episodes"]
    start = perf_counter()

    def open_runner(seed, q_steps):
        return greedy_rollouts(args, unit, agent_state, seed, q_steps=q_steps)

    successful, failed, blocks = collect_wins(
        args.seed, settings, target, open_runner,
        lambda runner, batch, episode, q_steps: store_reference_q(episode, q_steps))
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
    args.max_agents = protocol["sizes"]["max_agents"]
    args.max_state_shape = max(unit["info"]["state_shape"] for unit in units.values())
    args.obs_shape = first["info"]["obs_shape"]
    args.state_shape = args.max_state_shape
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
    """Group maxima for the legacy interface. PIN reads the actual batch sizes."""
    args.n_agents = protocol["sizes"]["max_agents"]
    args.agent_id_dim = protocol["sizes"]["max_agents"]
    args.n_actions = protocol["sizes"]["n_actions"]
    # Each batch supplies its actual roster; these maxima are for legacy padding.
    return args


def restore_validation(source, pool, block, evaluate_missing):
    """Reuse matching prefix episodes, sharing any supplement among sibling forks."""
    if pool.get("reference_validation") == block:
        return
    import fcntl
    seeds = block["seeds"]
    count = block["episodes_per_seed"]
    cache = source / ("validation_" + "_".join(map(str, seeds)) + f"_x{count}.json")
    with cache.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not cache.exists():
            rows = []
            log = source / "reference_validation.jsonl"
            if log.exists():
                for line in log.read_text().splitlines():
                    row = json.loads(line)
                    if row["task"] == pool["task"] and row["phase"] == 0:
                        rows = row["outcomes"]
                        break
            kept = {seed: [r for r in rows if r["seed"] == seed][:count] for seed in seeds}
            missing = [seed for seed in seeds if len(kept[seed]) != count]
            extra = evaluate_missing(missing)["outcomes"] if missing else []
            for seed in missing:
                kept[seed] = [r for r in extra if r["seed"] == seed]
            result = rollout_summary(pool["task"], [r for seed in seeds for r in kept[seed]])
            write(cache, dict(result, added_seeds=missing, checkpoint=pool["reference_checkpoint"],
                              added_steps=sum(r["length"] for r in extra)))
        result = json.loads(cache.read_text())
    initialize_validation(pool, result["win_rate"], **block)
    pool["validation_source"] = str(cache)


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
        write(out / "resolved_config.json", dict(protocol=protocol, runtime=vars(args)))
        dims = {}
        if (protocol.get("continual_method") or {}).get("name") == "macpro":
            dims = {key: max(u["info"][field] for u in units.values())
                    for key, field in [("state_dim", "state_shape"), ("obs_dim", "obs_shape"),
                                       ("n_actions", "n_actions"), ("max_agents", "n_agents")]}
        continual = build_continual_method(protocol.get("continual_method"), args, seed=seed, **dims)
        learner.continual_method = continual
        if continual is not None and continual.name == "agem":
            continual.task_layouts = {
                task: (unit["augmented"], unit["groups"]) for task, unit in units.items()}
        replay = (SMACSequenceReplay(args.buffer_size,
                                     history_episodes_per_task=args.er_history_episodes_per_task)
                  if args.replay_on_switch == "er" else None)
        write(out / "env_info.json", dict(
            sizes=protocol["sizes"],
            parameters={row["task"]: row for row in runtime["parameters"]},
            sc2path=runtime["sc2path"], maps_dir=runtime["maps_dir"],
            tasks={task: dict(unit["info"], action_layout=unit["layout"]) for task, unit in units.items()}))

        update_log = None
        if args.method in PREFERENCE_METHODS and protocol[args.method]["weight"]:
            update_log = args.method

            def record_preference(row):
                log_preference(out, metrics, update_log, row, updates + 1, method=args.method,
                               histogram=args.method != VALUE_CLONING_METHOD)

            settings = dict(protocol[args.method],
                            batch_episodes=protocol["action_set"]["batch_episodes"])
            if args.method in (IGAPR_METHOD, VALUE_CLONING_METHOD):
                settings["batch_episodes_per_task"] = protocol["action_set"]["batch_episodes_per_task"]
            first_unit = units[protocol["tasks"][0]]
            if args.method == VALUE_CLONING_METHOD:
                preferences = ValueCloningPreference(settings, np.random.default_rng(seed),
                                                     first_unit["augmented"], first_unit["groups"],
                                                     record_preference)
            else:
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
            row = evaluation_rows(args, protocol, units[task], reference_state, task, continual=continual)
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
            if replay is not None:
                replay.history = History.load(source / "prefix_replay.th")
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
                validation = protocol.get("reference_validation") if args.method == IGAPR_METHOD else None
                if validation:
                    first = protocol["tasks"][0]
                    restore_validation(source, pool, task_block(protocol, first, validation),
                        lambda seeds: evaluation_rows(args, dict(protocol, evaluation=dict(
                            validation, seeds=seeds, task_seed_stride=0)), units[first], agent_snapshot(), first))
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
                replay.start(task)
            capacity = args.buffer_size if replay is None else replay.current_capacity
            buffer = make_task_buffer(unit, capacity)
            batch_size = args.batch_size if replay is None else replay.current_count(args.batch_size)
            if continual is not None:
                def probe_runner(name, state, seed_offset):
                    return greedy_rollouts(args, units[name], state, (seed + seed_offset + phase * 1009) % (2 ** 31))

                details = routing.start(continual, learner, task, phase, probe_runner)
                append(out / "continual_task_updates.jsonl", dict(event="start", **details))
            record_replay = replay is not None
            begin = t_env
            nominal_start, nominal_end, end = stage_bounds(protocol["stages"], phase, begin,
                                                           cumulative=protocol.get("phase_boundary") == "cumulative")
            log_task_epsilon(runner, out, phase, task, "start")
            replay_meta = {}
            if replay is not None:
                replay_meta["replay_task_episodes"] = replay.counts()
                if args.er_history_episodes_per_task is not None:
                    replay_meta["replay_history_episodes_per_task"] = args.er_history_episodes_per_task
            enter_stage(out, preferences, phase, task, begin, end,
                        n_agents=unit["info"]["n_agents"], n_enemies=unit["layout"]["n_enemies"],
                        n_actions=unit["info"]["n_actions"], episode_limit=unit["info"]["episode_limit"],
                        env_seed=unit["args"].env_args["seed"], replay_mode=args.replay_on_switch,
                        **replay_meta)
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
                routing.observe(continual, learner, batch, runner.t_env, append, out)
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
            curve["nominal_step"] = nominal_end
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
            if protocol.get("prefix_only") and protocol.get("save_prefix_replay"):
                carry = SMACSequenceReplay(args.buffer_size)
                carry.finish(task, buffer)
                History.save(out / "prefix_replay.th", carry.history)
                del carry
            stage_buffer = (
                buffer
                if preferences is not None
                and _resolved_action_set(args.method, protocol["action_set"])["episode_selection"] == "td_top_return"
                else None
            )
            del buffer
            if preferences is not None:
                preferences.phase, preferences.task = phase, task
                status("collecting_memory")
                pool = collect_memory(args, protocol, unit, reference, checkpoint, preferences, out,
                                      mac=mac, buffer=stage_buffer)
                stage_buffer = None
                preferences.history[phase] = pool
                if args.method == IGAPR_METHOD:
                    validation = protocol.get("reference_validation")
                    scores = row
                    if validation:
                        scores = {}
                        for seen in row:
                            result = evaluation_rows(args, dict(protocol, evaluation=validation),
                                                     units[seen], reference, seen)
                            scores[seen] = log_validation(
                                out, result, phase=phase, t_env=t_env,
                                purpose="new_pool" if seen == task else "refresh",
                                checkpoint=pool["reference_checkpoint"])
                        initialize_validation(pool, scores[task], **task_block(protocol, task, validation))
                    else:
                        initialize_pool(pool, scores[task])
                    History.save(PreferenceHistory.phase_path(out, phase) / "success.th", pool)
                    refresh_history(
                        mac, preferences.history, phase, pool["reference_checkpoint"], out,
                        args.method, protocol["action_set"]["batch_episodes"],
                        validation["comparison"] if validation else "gt", scores.__getitem__,
                        lambda old: (units[old]["augmented"], units[old]["groups"]))
            if protocol.get("prefix_only"):
                History.save(out / "fork.th", dict(
                    agent=mac.agent.state_dict(), target_agent=learner.target_mac.agent.state_dict(),
                    mixer=learner.mixer.state_dict(), target_mixer=learner.target_mixer.state_dict(),
                    optimizer=learner.optimiser.state_dict(), target_episode=learner.last_target_update_episode,
                    log_stats_t=learner.log_stats_t, epsilon=mac.action_selector.epsilon,
                    counters=(episode, updates, t_env), records=(initial, before, latest, results),
                    rng=rng_state(), preference_rng=preferences.rng.bit_generator.state if preferences is not None else None,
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
    retention = json.loads((run / "retention.json").read_text())["stages"]
    checkpoint = run / retention[-1]["checkpoint"]
    state = th.load(checkpoint / "agent.th", map_location="cpu")
    units = build_units(args, protocol, base.Logger(logging.getLogger("smac_sequence_final")))
    try:
        if protocol.get("final_seeds"):
            protocol = dict(protocol, evaluation=dict(protocol["evaluation"], seeds=protocol["final_seeds"]))
        if "final_evaluation" in protocol:
            protocol = dict(protocol, evaluation=protocol["final_evaluation"])
        continual = routing.restore(protocol, args, checkpoint)
        rows = [evaluation_rows(args, protocol, units[task], state, task, episodes, continual)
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
        if options.episodes is None and "final_evaluation" in protocol:
            final = protocol["final_evaluation"]
            options.episodes = len(final["seeds"]) * final["episodes_per_seed"]
        if not options.episodes or options.episodes < 1:
            parser.error("independent evaluation requires positive --episodes")
        evaluate_final(options.evaluate_run, protocol, out, options.episodes)
    else:
        train_sequence(protocol, options.seed, out)


if __name__ == "__main__":
    main()

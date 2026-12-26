"""SMACv2 sequence orchestration for VDN and QMIX with optional preference replay."""
import argparse
from functools import partial
import json
import logging
import os
from pathlib import Path
import random
from time import perf_counter
import traceback
from types import SimpleNamespace

import train as base
from action_set_rollouts import augmented_scheme, greedy_runner, layout
from action_set_evaluation import evaluate_final, evaluate_task, evaluation_settings
from drivers.continual.memory.action_set import (
    collect_memory, label_group_memory, label_records, reference_record,
    restore_aspr_shared_memory, restore_group_shared_memory,
)
from hetero_environment import ExactProtoss
from learners.action_set_preference import ActionSetPreference, batch_episodes, preference_loss
from components.task_replay import log_first_replay_batch, make_replay_buffer, start_replay_task, restore_replay_buffer
from learners.ranking_preference import (
    RankPositionPreference,
    RankingPreference,
    aggregate_pair_filter_statistics,
    semantic_pair_statistics,
)
from learners.value_cloning import METHOD as VALUE_CLONING_METHOD, ValueCloningPreference
from learners.selected_frpr import SelectedFRPR
from learners.semantic_pairs import SemanticPairSelection
from learners.pair_ablation import PairAblationPreference, aggregate_ablation_statistics
from learners.pair_tc import TCPPreference
from learners.pair_distance import PairDistancePreference
from learners.pair_gap_matched import PairGapMatchedPreference
from drivers.continual.aspr_group_export import export_group_results
from common.pear import task_block
from action_set_protocol import (
    ASPR_MAX_METHODS, FORK_ROLES, PAIR_METHODS, PAIR_DISTANCE, PAIR_GAP_FAR_MID,
    PREFERENCE_RANK_METHODS, HISTORY_RANK_METHODS, SELECTED_METHODS, TOPK_VARIANTS,
    CPR_SIMPLE_METHODS, RANK_POSITION_METHODS, matching_shared_protocol, validate, validate_fork,
)
from common.preference_timing import capture_update
from continual_methods import build as build_continual_method
from continual_methods.base import scalar_diagnostics
from common.checkpoints import cpu_snapshot, parent_hash_fields, restore_preference_state, save_models
from common.preference_prefix import copy_prefix_memory, load_preference_state, reference_input_hash, save_preference_state
from common.evaluation import isolated_rollouts, record_seen_tasks
from common.metrics import Metrics, record_evaluation
from common.records import attach_legacy_metrics, log_preference, log_validation
from common.exploration import epsilon_on_switch
from common.runtime import enter_stage, episode_spec, restore_rng, stage_bounds, td_sample
from drivers.continual.memory import History, PreferenceHistory
from drivers.continual.memory.collection import collect_from_buffer
from drivers.continual.memory.episodes import pack_episode
from drivers.continual.memory.fixed_starts import update_pool as update_fixed_starts
from drivers.continual.memory.fixed_reference import attach_reference_pool
from drivers.continual.memory.cpr_simple import (
    initialize_pool as initialize_simple_pool,
    initialize_validation,
    refresh_history,
)
from drivers.continual.memory.cpr import update_pool as update_cpr_pool, restore_history as restore_cpr_history
import numpy as np
import torch as th
from continual_methods import routing


base.environments["action_set_protoss"] = ExactProtoss
ROOT = base.ROOT


def config(protocol, seed, out):
    from common.prefix_spec import baseline_config
    cfg = baseline_config(ROOT, protocol["algorithm"])
    use_cuda = th.cuda.is_available()
    cfg.update(env="action_set_protoss", seed=seed, use_cuda=use_cuda,
               device="cuda:0" if use_cuda else "cpu", local_results_path=str(out),
               algorithm=protocol["algorithm"], method=protocol["method"],
               t_max=sum(stage["steps"] for stage in protocol["stages"]),
               epsilon_on_switch=epsilon_on_switch(protocol),
               replay_on_switch=protocol.get("replay_on_switch", "ft"),
               er_history_episodes_per_task=protocol.get("er_history_episodes_per_task"),
               gradient_monitor_interval=protocol.get("gradient_monitor_interval", 0),
               optimizer=protocol.get("optimizer", "rmsprop"),
               action_set=protocol["action_set"])
    if protocol.get("igapr_fixed_starts"):
        cfg["igapr_fixed_starts"] = protocol["igapr_fixed_starts"]
    if protocol.get("full_shared_prefix"):
        cfg["full_shared_prefix"] = True
    if protocol.get("igapr_pair_selection"):
        cfg["igapr_pair_selection"] = protocol["igapr_pair_selection"]
    if protocol.get("own_policy_history"):
        cfg["own_policy_history"] = True
    if protocol.get("rank_position_diagnostics"):
        cfg["rank_position_diagnostics"] = True
    if protocol.get("continual_method"):
        cfg["continual_method"] = protocol["continual_method"]
    if protocol["method"] in PREFERENCE_RANK_METHODS:
        cfg[protocol["method"]] = protocol[protocol["method"]]
    cfg["env_args"].update(seed=seed, game_version=protocol.get("sc2_game_version", "4.10"),
                           rosters=protocol["tasks"])
    return cfg


def train_sequence(protocol, seed, out, role=None, parent=None, capture_timing=False):
    validate_fork(protocol, role, parent)
    full_shared = bool(protocol.get("full_shared_prefix"))
    save_replay = role == "shared-prefix" or protocol.get("save_final_replay", False)
    if full_shared and role not in ("shared-prefix", "shared-branch"):
        raise ValueError("full_shared_prefix requires shared-prefix or shared-branch")
    started_at = perf_counter()
    if capture_timing and (role != "shared-branch" or protocol["method"] != "topk_preference"
                           or protocol["topk_preference"]["k"] != 1):
        raise ValueError("timing capture requires a shared TKPR-K1 branch")
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    args = SimpleNamespace(**config(protocol, seed, out))
    if role:
        args.preference_role = role
        args.parent = str(parent) if parent else None
        args.preference_weight = (protocol[protocol["method"]]["weight"]
                                  if role not in ("release", "pair-reference")
                                  and protocol["method"] in PREFERENCE_RANK_METHODS else 0.0)
    if capture_timing:
        args.capture_timing = True
    logger = base.Logger(logging.getLogger(out.name))
    attach_legacy_metrics(logger, out)
    metric_method = "aspr_max_preference" if args.method in ASPR_MAX_METHODS else args.method
    metrics = Metrics(out, args.algorithm, metric_method, seed, **({"role": role} if role else {}))
    runner = base.EpisodeRunner(args, logger)
    phase = episode = updates = 0

    def status(state, **extra):
        if full_shared:
            extra["elapsed_seconds"] = perf_counter() - started_at
        base.write(out / "status.json", dict(status=state, phase=phase, t_env=runner.t_env,
                                            episode=episode, updates=updates, **extra))

    try:
        info = runner.get_env_info()
        expected_layout = layout(runner)
        if (expected_layout["n_agents"], expected_layout["n_enemies"], expected_layout["map_type"],
                expected_layout["attack_offset"], expected_layout["n_actions"]) != (5, 5, "protoss_gen", 6, 11):
            raise ValueError(f"unsupported SMACv2 Protoss action/agent layout: {expected_layout}")
        args.n_agents, args.n_actions, args.state_shape = info["n_agents"], info["n_actions"], info["state_shape"]
        args.obs_shape = info["obs_shape"]
        args.max_agents = info["n_agents"]
        args.max_state_shape = info["state_shape"]
        if args.method == "topk_preference" and protocol[args.method]["k"] >= args.n_actions:
            raise ValueError(f"topk_preference.k must be at most n_actions - 1 ({args.n_actions - 1})")
        base.write(out / "config.json", vars(args))
        base.write(out / "resolved_config.json", dict(protocol=protocol, runtime=vars(args)))
        selection = protocol.get("igapr_pair_selection")
        semantic_layout = None
        if selection:
            semantic_layout = dict(expected_layout, action_semantics=runner.env.wrapped.env.get_action_semantics())
            info = dict(info, semantic_action_layout=semantic_layout)
        base.write(out / "env_info.json", dict(info, action_layout=expected_layout))
        scheme, groups, preprocess = spec = episode_spec(info)
        # Obtain the same derived action-onehot spec used by both the runner and MAC.
        augmented = augmented_scheme(spec)
        mac = base.controllers[args.mac](augmented, groups, args)
        runner.setup(*spec, mac)
        learner = base.learners[args.learner](mac, augmented, logger, args)
        continual = build_continual_method(protocol.get("continual_method"), args,
                                           scheme=augmented, groups=groups, seed=seed)
        if continual is not None:
            learner.continual_method = continual
        for network in (mac.agent, learner.target_mac.agent):
            for module in network.modules():
                module._forward_hooks.clear()  # No activation instrumentation in this driver.
        if args.use_cuda:
            learner.cuda()
        settings = protocol["action_set"]
        method = protocol["method"]
        aspr = method == "aspr_preference"
        aspr_group = method in ("aspr_3g_preference", "aspr_3g_adjacent_preference", "aspr_4g_preference")
        selected_frpr = method in SELECTED_METHODS
        pair_ablation = method in PAIR_METHODS
        fixed_reference = protocol.get("fixed_reference_history", False)
        legacy_own_policy = protocol.get("own_policy_history", False)
        cpr_simple = method in CPR_SIMPLE_METHODS
        shared_history = PreferenceHistory()
        anchor_rank = RANK_POSITION_METHODS.get(method)
        if method == "topk_preference" and protocol.get("rank_position_diagnostics"):
            anchor_rank = 1

        def record_preference(row):
            if method == "tkpr_cpr":
                for historical in row["historical_tasks"]:
                    count = historical["raw_decision_states"]
                    historical["effective_coverage_of_raw_decisions"] = (
                        historical["valid_states"] / count if count else None)
            if pair_ablation:
                row["pair_ablation_stats"] = aggregate_ablation_statistics(row["historical_tasks"])
            if method in ("full_rank_preference", "full_rank_preference_unfiltered",
                            "full_rank_preference_raw", "full_rank_preference_raw_loss", "aspr_preference",
                            "aspr_3g_preference", "aspr_3g_adjacent_preference", "aspr_4g_preference"):
                row["pair_filter_stats"] = aggregate_pair_filter_statistics(row["historical_tasks"])
            if aspr or aspr_group:
                history = row["historical_tasks"]
                totals = row["pair_filter_stats"]
                violations = sum(item["pair_violations"] for item in history)
                pairs = totals["valid_pairs"]
                totals.update(pair_violations=violations, pair_violation_rate=violations / pairs if pairs else None)
                if aspr:
                    for name in ("average_good_set_size", "singleton_ratio", "all_action_ratio"):
                        weighted = sum(item[name] * item["decision_states"] for item in history if item["decision_states"])
                        totals[name] = weighted / row["decision_states"] if row["decision_states"] else None
            log_preference(out, metrics, update_log, row, updates + 1, method=method,
                           histogram=method in ("topk_preference", *TOPK_VARIANTS) and not selection)

        def record_gradients(values):
            metrics.gradients(phase, task, runner.t_env, updates + 1, values)
            for name, value in values.items():
                if value is not None:
                    logger.log_stat(name, value, runner.t_env)

        preference = None
        refresh_rng = np.random.default_rng(seed + 170071) if method == "tkpr_refresh" else None
        if method in ASPR_MAX_METHODS and settings["weight"]:
            update_log = "aspr_max_preference"
            preference = ActionSetPreference(settings, np.random.default_rng(seed), augmented, groups,
                                             record_preference)
        elif method in PREFERENCE_RANK_METHODS and protocol[method]["weight"] and role != "release":
            update_log = method
            if method == "tkpr_cpr":
                update_log = "tkpr_cpr_preference"
            ranking = dict(protocol[method], batch_episodes=settings["batch_episodes"])
            if method in ("tkpr_refresh", VALUE_CLONING_METHOD) or cpr_simple:
                ranking["batch_episodes_per_task"] = settings["batch_episodes_per_task"]
            if method == VALUE_CLONING_METHOD:
                preference = ValueCloningPreference(ranking, np.random.default_rng(seed),
                                                    augmented, groups, record_preference)
            elif pair_ablation:
                preference_type = (TCPPreference if protocol.get("pair_ablation_experiment") == "tc_coverage"
                                   else PairGapMatchedPreference if method == "pair_gap_matched_non_top1"
                                   else PairDistancePreference if method in (*PAIR_DISTANCE, *PAIR_GAP_FAR_MID)
                                   else PairAblationPreference)
                preference = preference_type(PAIR_METHODS[method], ranking, np.random.default_rng(seed),
                                             augmented, groups, record_preference)
            elif anchor_rank is not None:
                preference = RankPositionPreference(anchor_rank, ranking, np.random.default_rng(seed),
                                                    augmented, groups, record_preference)
            elif selected_frpr:
                preference = SelectedFRPR(method, ranking, np.random.default_rng(seed), augmented, groups,
                                          record_preference)
            else:
                preference = RankingPreference(method, ranking, np.random.default_rng(seed), augmented, groups,
                                                record_preference)
                if semantic_layout is not None:
                    selector = SemanticPairSelection(selection, semantic_layout, args.device, seed)
                    preference.loss = partial(preference.loss, pair_selector=selector)
                    preference.statistics = semantic_pair_statistics

        stages = protocol["stages"]
        evaluation = protocol["evaluation"]
        periodic_seen_tasks = protocol.get("periodic_seen_tasks", True)
        initial, before, latest, results = {}, {}, {}, []
        probes = History()

        def agent_snapshot():
            return cpu_snapshot(mac.agent)

        def probe_error(task, error):
            base.append(out / "action_set_probe_errors.jsonl", dict(phase=phase, task=task, error=error))

        def evaluate(reference, task, label, probe_records=None, **curve_location):
            focus = label in ("stage_end", "initial_reference", "next_unseen")
            row = evaluate_task(args, spec, expected_layout, reference, task,
                                evaluation_settings(protocol, task, focus), probe_records=probe_records,
                                probe_limit=settings["probe_episodes_per_seed"],
                                log_probe_error=lambda error: probe_error(task, error),
                                continual=continual if label != "initial_reference" else None)
            record_evaluation(out, metrics, dict(phase=phase, label=label, t_env=runner.t_env,
                                                 **row, **curve_location))
            return row["win_rate"]

        def evaluate_seen(reference, tasks, curve_location):
            record_seen_tasks(tasks, lambda seen: evaluate(reference, seen, "periodic_seen", **curve_location))

        validation = protocol.get("reference_validation") if cpr_simple else None

        def validate_reference(reference, task, purpose, checkpoint, source_phase):
            block = task_block(protocol, task, validation)
            result = evaluate_task(args, spec, expected_layout, reference, task, block)
            return log_validation(out, result, phase=phase, purpose=purpose, t_env=runner.t_env,
                                  checkpoint=str(checkpoint), source_phase=source_phase, **block)

        def seed_reference_pool(pool, reference, checkpoint, source_phase, purpose):
            rate = validate_reference(reference, pool["task"], purpose, checkpoint, source_phase)
            initialize_validation(pool, rate, **task_block(protocol, pool["task"], validation))

        def save_fork_state():
            save_preference_state(out, learner, runner, protocol, seed, role, parent,
                                  episode=episode, updates=updates, checkpoint=results[-1]["checkpoint"],
                                  preference=preference, continual=continual)

        def attach_fixed_reference_pool(source_phase):
            row = attach_reference_pool(preference.history, shared_history, parent, out, source_phase)
            row.update(preference_class=type(preference).__name__,
                       loss_function=preference.loss.__module__ + "." + preference.loss.__name__)
            base.append(out / "fixed_reference_memory.jsonl", row)

        def prepare_shared_pair_pool(source_phase):
            pool = shared_history[source_phase]
            prior_budget = sum(item["pair_budget"] for item in preference.history.values())
            if isinstance(preference, TCPPreference):
                preference.mask_root = Path(protocol["tc_mask_root"]) if protocol.get("tc_mask_root") else parent / "offline_tc"
            episodes, audit = preference.prepare_pool(pool, prior_budget=prior_budget)
            preference.history[source_phase] = dict(pool, episodes=episodes, pair_budget=audit["valid_pairs"])
            path = out / "pair_ablation_memory" / f"phase{source_phase:04d}"
            History.save(path / "selection.th", [ep["pair_mask"] for ep in episodes])
            base.write(path / "summary.json", dict(
                selection=PAIR_METHODS[method], pair_seed=preference.settings["pair_seed"],
                source_pool=str(PreferenceHistory.phase_path(parent, source_phase) / "success.th"),
                **audit))

        def prepare_selected_history(current_task):
            import hashlib

            latest_pools = {pool["task"]: (source_phase, pool)
                            for source_phase, pool in preference.history.items()
                            if pool["task"] != current_task and pool["episodes"]}
            audits = []
            for source_phase, pool in latest_pools.values():
                if "shapley_coverage" in pool:
                    audits.append(pool["shapley_coverage"])
                    continue
                trace_path = preference.settings.get("trace_pools", {}).get(str(source_phase))
                if trace_path:
                    trace_pool = History.load(trace_path)
                    checkpoint = out / pool["reference_checkpoint"]
                    if (trace_pool["task"] != pool["task"] or trace_pool["phase"] != source_phase
                            or trace_pool["layout"] != expected_layout or not trace_pool["episodes"]
                            or trace_pool["reference_sha256"] != hashlib.sha256(checkpoint.read_bytes()).hexdigest()):
                        raise ValueError(f"Trace pool does not match task, layout and old checkpoint: {trace_path}")
                    pool = dict(pool, episodes=trace_pool["episodes"])
                prepared, audit = preference.prepare_pool(pool)
                audits.append(audit)
                if audit["covered"] == audit["required"]:
                    preference.history[source_phase] = dict(prepared, shapley_coverage=audit)
            required = sum(row["required"] for row in audits)
            covered = sum(row["covered"] for row in audits)
            base.append(out / "shapley_coverage.jsonl", dict(
                phase=phase, task=current_task, required=required, covered=covered,
                coverage=covered / required if required else None, pools=audits))
            if covered != required:
                raise ValueError(f"Incomplete {method} coverage before phase {phase}: {covered}/{required}; "
                                 "see shapley_coverage.jsonl")

        first_phase = 0
        prefix_buffer = None
        if parent:
            managed_parent = os.environ.get("MARL_PREFIX_FINGERPRINT") if role == "shared-branch" else None
            state, parent_protocol, prefix_buffer, full_restore = load_preference_state(
                parent, out, protocol, seed, role, managed_parent=managed_parent,
                replay_on_switch=args.replay_on_switch, fixed_reference=fixed_reference or legacy_own_policy,
                pair_ablation=pair_ablation)
            report = json.loads((parent / "retention.json").read_text())
            if pair_ablation or fixed_reference or legacy_own_policy:
                report["stages"] = report["stages"][:1]
                # Z must be treated as unseen when restoring at the S boundary.
                next_task = stages[1]["task"]
                before_first_training = {next_task: report["before_first_training"][next_task]}
            else:
                before_first_training = report["before_first_training"]
            if role == "shared-branch" and len(report["stages"]) != 1:
                raise ValueError("a shared prefix must contain exactly its first stage")
            initial, before = report["initial_reference"], before_first_training
            for entry in report["stages"]:
                latest[entry["task"]] = entry["win_rates"][entry["task"]]
                results.append(dict(entry, checkpoint=str(parent / entry["checkpoint"])))
            first_phase = len(results)
            phase = first_phase
            episode, updates = restore_preference_state(
                learner, runner, results[-1]["checkpoint"], state, full_shared=full_shared,
                continual=continual, device=args.device)
            if managed_parent:
                # Preserve distribution RNG while using the child's complete task table.
                runner.env.wrapped.env_key_to_distribution_map["team_gen"].rosters = args.env_args["rosters"]
            if preference is not None:
                preference.rng.bit_generator.state = state["preference_rng"]
                if full_shared:
                    branch_selection = settings.get("episode_selection", "win_only")
                    parent_selection = parent_protocol.get("action_set", {}).get("episode_selection", "win_only")
                    if branch_selection != parent_selection:
                        stage0_task = stages[0]["task"]
                        stage0_checkpoint = Path(results[0]["checkpoint"])
                        if branch_selection == "td_top_return":
                            if prefix_buffer is None:
                                raise ValueError("td_top_return branch restoring from a non-td_top_return parent requires prefix_replay.th")
                            pool = collect_from_buffer(
                                mac, augmented, groups, prefix_buffer, stage0_task, 0,
                                str(stage0_checkpoint / "agent.th"), settings, out, layout=expected_layout,
                            )
                        else:
                            pool = collect_memory(
                                args, spec, expected_layout, agent_snapshot(), stage0_checkpoint,
                                stage0_task, 0, settings, out,
                            )
                        if cpr_simple and not validation:
                            initialize_simple_pool(pool, results[0]["win_rates"][stage0_task])
                            History.save(PreferenceHistory.phase_path(out, 0) / "success.th", pool)
                        preference.history[0] = pool
                        parent_pool = History.load(PreferenceHistory.phase_path(parent, 0) / "success.th")
                        full_restore.update(
                            parent_memory_input_hash=reference_input_hash(parent_pool),
                            branch_memory_input_hash=reference_input_hash(pool),
                            rebuilt_memory_from_parent=True,
                            parent_episode_selection=parent_selection,
                            branch_episode_selection=branch_selection,
                        )
                    else:
                        full_restore.update(copy_prefix_memory(
                            parent, out, method, preference.history,
                            initial_win_rate=results[0]["win_rates"][stages[0]["task"]] if cpr_simple else None))
                elif fixed_reference:
                    shared_history.restore_success(parent, range(len(stages) - 1), require_old_q=True)
                    attach_fixed_reference_pool(0)
                elif pair_ablation:
                    shared_history.restore_success(parent, range(len(stages) - 1), require_old_q=True)
                    prepare_shared_pair_pool(0)
                elif aspr and role == "shared-branch":
                    restore_aspr_shared_memory(preference.history, parent, range(first_phase),
                                               settings, augmented, groups, out)
                elif aspr_group and role == "shared-branch":
                    restore_group_shared_memory(preference.history, parent, range(first_phase),
                                                augmented, groups, protocol[method], out)
                elif method == "tkpr_cpr":
                    creation_phases = {}
                    for i, stage in enumerate(stages[:first_phase]):
                        creation_phases.setdefault(stage["task"], i)
                    restore_cpr_history(preference.history, parent, creation_phases.values(), out)
                else:
                    preference.history.restore_success(parent, range(first_phase),
                                                       require_old_q=method in HISTORY_RANK_METHODS,
                                                       require_good=aspr, require_group=aspr_group)
                if cpr_simple and not full_shared and not validation:
                    # The archived own-policy branch loads only A, by the common restore path.
                    for pool_phase, pool in preference.history.items():
                        initialize_simple_pool(pool, results[pool_phase]["win_rates"][pool["task"]])
                        History.save(PreferenceHistory.phase_path(out, pool_phase) / "success.th", pool)
                if cpr_simple:
                    for pool_phase, pool in preference.history.items():
                        if validation:
                            source_phase = pool.get("reference_q_phase", pool_phase)
                            checkpoint = Path(results[source_phase]["checkpoint"]) / "agent.th"
                            reference = th.load(checkpoint, map_location="cpu")
                            seed_reference_pool(pool, reference, checkpoint, source_phase, "restored_reference")
                            pool["reference_q_checkpoint"] = str(checkpoint)
                            History.save(PreferenceHistory.phase_path(out, pool_phase) / "success.th", pool)
                        base.append(out / "own_policy_memory.jsonl", dict(
                            task=pool["task"], pool_phase=pool_phase, collection_phase=pool["collection_phase"],
                            successful=len(pool["episodes"]), reference_win_rate=pool["reference_win_rate"],
                            reference_checkpoint=pool["reference_checkpoint"], reused_own_A_prefix=pool_phase == 0))
            elif full_shared:
                full_restore.update(copy_prefix_memory(parent, out, method))
            restore_rng(state["rng"])
            parent_hash = dict(parent_model_hash=state["model_hash"])
            if getattr(mac.agent, "loaded_legacy_fc1", False):
                # VDN mixers are parameter-free. Only the two Agent states enter the hash.
                online = th.load(Path(results[-1]["checkpoint"]) / "agent.th", map_location="cpu")
                parent_hash = parent_hash_fields(state, (online, state["target_agent"]))
            base.write(out / "branch_restore.json", dict(
                parent=str(parent), checkpoint=results[-1]["checkpoint"], role=role,
                preference_weight=args.preference_weight,
                t_env=runner.t_env, episode=episode, updates=updates,
                last_target_update_episode=learner.last_target_update_episode,
                model_hash=base.parameter_hash(learner), **parent_hash,
                **full_restore,
                **({"continual_state_tasks": continual.tasks_seen}
                   if continual is not None else {}),
                engine="new SC2 process, distribution RNG restored"))
            if managed_parent:
                def eval_inputs(p):
                    return [(name, p["tasks"][name]) for name in
                            dict.fromkeys(stage["task"] for stage in p["stages"])]

                if (eval_inputs(parent_protocol) != eval_inputs(protocol)
                        or parent_protocol["stages"][1]["task"] != stages[1]["task"]):
                    # The existing FWT formula uses the child's initial and unseen evaluations.
                    phase, prefix_step = 0, runner.t_env
                    runner.t_env = 0
                    reference = th.load(parent / "prefix_initial_agent.th", map_location="cpu")
                    initial = {name: evaluate(reference, name, "initial_reference")
                               for name, _ in eval_inputs(protocol)[1:]}
                    runner.t_env = prefix_step
                    before = {}
                    next_task = stages[first_phase]["task"]
                    if next_task != stages[0]["task"]:
                        before[next_task] = evaluate(agent_snapshot(), next_task, "next_unseen")
                    phase = first_phase
        status("running")
        if not parent:
            reference = agent_snapshot()
            if role == "shared-prefix" and os.environ.get("MARL_MANAGED_PREFIX"):
                th.save(reference, out / "prefix_initial_agent.th")
            for task in dict.fromkeys(stage["task"] for stage in stages if stage["task"] != stages[0]["task"]):
                initial[task] = evaluate(reference, task, "initial_reference")

        er_buffer = None
        if args.replay_on_switch == "er":
            er_buffer = make_replay_buffer(args, [stage["task"] for stage in stages],
                                           scheme, groups, info["episode_limit"] + 1, preprocess)
            if prefix_buffer is not None:
                er_buffer = restore_replay_buffer(er_buffer, prefix_buffer, [stages[0]["task"]])
        # FT has restored the A buffer; the existing B switch discards it and starts empty.
        prefix_buffer = None

        stop_phase = {"prefix": len(stages) - 1, "shared-prefix": 1,
                      "pair-reference": len(stages) - 1}.get(role, len(stages))
        if role == "pair-reference" and protocol.get("pair_ablation_experiment") == "tc_coverage":
            stop_phase = len(stages)
        training_preference = None if role in ("shared-prefix", "pair-reference") else preference
        monitor_interval = args.gradient_monitor_interval
        for phase in range(first_phase, stop_phase):
            stage = stages[phase]
            task = stage["task"]
            seen_tasks = dict.fromkeys(item["task"] for item in stages[:phase + 1])
            if selected_frpr and training_preference is not None:
                prepare_selected_history(task)
            begin = runner.t_env
            phase_started = perf_counter()
            phase_initial_updates, phase_initial_episodes = updates, episode
            nominal_start, nominal_end, end = stage_bounds(
                stages, phase, begin, cumulative=protocol.get("phase_boundary") == "cumulative")
            buffer = er_buffer
            if buffer is None:
                buffer = base.ReplayBuffer(scheme, groups, args.buffer_size, info["episode_limit"] + 1,
                                           preprocess=preprocess, device="cpu")
            replay_state = start_replay_task(buffer, task)
            runner.env.set_task(task)
            base.log_task_epsilon(runner, out, phase, task, "start")
            if continual is not None:
                def probe_runner(name, state, seed_offset):
                    return greedy_runner(args, spec, expected_layout, state, name,
                                         (seed + seed_offset + phase * 1009) % (2 ** 31))

                start_row = routing.start(continual, learner, task, phase, probe_runner)
                row = dict(start_row, phase=phase, task=task, t_env=runner.t_env,
                           event="task_start")
                base.append(out / "continual_task_updates.jsonl", row)
                metrics.record("Mechanism", phase, task, runner.t_env,
                               scalar_diagnostics(start_row), event="continual_task_start")
            enter_stage(out, preference, phase, task, begin, end, **replay_state)
            status("running")
            evaluate(agent_snapshot(), task, "phase_start", trained_task=task,
                     training_seed=seed, nominal_step=nominal_start)
            interval = evaluation["interval"]
            next_eval = begin + interval
            timing_points = ([(part, begin + (end - begin) * part // 4) for part in (1, 2, 3)]
                             if capture_timing else [])
            while runner.t_env < end:
                with th.no_grad():
                    batch = runner.run()
                buffer.insert_episode_batch(batch)
                if buffer.can_sample(args.batch_size):
                    sample = td_sample(buffer, args.batch_size, args.device)
                    diagnostics = {}
                    if monitor_interval and (updates + 1) % monitor_interval == 0:
                        diagnostics["gradient_monitor"] = record_gradients
                    while timing_points and runner.t_env >= timing_points[0][1]:
                        part, _ = timing_points.pop(0)
                        try:
                            capture_update(out, learner, sample, preference, phase, task,
                                           part, runner.t_env, episode, updates + 1)
                        except Exception:
                            logging.getLogger(out.name).exception("Could not capture a timing sample")
                    learner.train(sample, runner.t_env, episode, preference=training_preference, **diagnostics)
                    updates += 1
                    if continual is not None and continual.latest_update_stats:
                        base.append(out / "continual_method_updates.jsonl",
                                    dict(phase=phase, task=task, t_env=runner.t_env,
                                         update=updates, method=continual.name,
                                         **continual.latest_update_stats))
                    if replay_state:
                        log_first_replay_batch(buffer, base.append, out, phase, task, runner.t_env)
                        replay_state = {}
                routing.observe(continual, learner, batch, runner.t_env, base.append, out)
                episode += 1
                if episode % 25 == 0:
                    status("running")
                if interval and next_eval <= runner.t_env < end:
                    completed_intervals = (runner.t_env - begin) // interval
                    reference = agent_snapshot()
                    if periodic_seen_tasks:
                        curve_location = dict(trained_task=task, training_seed=seed,
                                              nominal_step=nominal_start + completed_intervals * interval)
                        # Keep the current task's existing event for reporting scripts.
                        evaluate(reference, task, "periodic", **curve_location)
                        evaluate_seen(reference, (seen for seen in seen_tasks if seen != task), curve_location)
                    else:
                        evaluate(reference, task, "periodic")
                    next_eval = begin + (completed_intervals + 1) * interval
            task_update = {}
            if continual is not None:
                # Importance collection (EWC/MAS) and episode memory (A-GEM) use
                # the completed task's own FT buffer before it is discarded.
                task_update = continual.on_task_end(learner, task, phase, buffer)
                row = dict(task_update, phase=phase, task=task, t_env=runner.t_env,
                           event="task_end")
                base.append(out / "continual_task_updates.jsonl", row)
            if full_shared and save_replay and ((role == "shared-prefix" and phase == 0) or phase + 1 == stop_phase):
                History.save(out / ("prefix_replay.th" if role == "shared-prefix" else "final_replay.th"), buffer)
            if full_shared:
                replay_counts = (buffer.counts() if hasattr(buffer, "counts")
                                 else {task: buffer.episodes_in_buffer})
            stage_buffer = buffer if settings.get("episode_selection") == "td_top_return" else None
            del buffer
            base.log_task_epsilon(runner, out, phase, task, "end")
            checkpoint = out / "models" / f"phase{phase:04d}_{runner.t_env}"
            save_models(learner, checkpoint)
            reference = agent_snapshot()
            probe_records = ([] if method in (*ASPR_MAX_METHODS, "aspr_preference", "aspr_3g_preference", "aspr_3g_adjacent_preference",
                                               "aspr_4g_preference") and preference is not None
                             and settings["probe_episodes_per_seed"] else None)
            row = {seen: evaluate(reference, seen, "stage_end", probe_records if seen == task else None)
                   for seen in seen_tasks}
            if periodic_seen_tasks:
                # Use the same periodic evaluation settings on both sides of a switch.
                evaluate_seen(reference, seen_tasks, dict(trained_task=task, training_seed=seed,
                                                           nominal_step=nominal_end))
            latest[task] = row[task]
            bwt = [value - latest[seen] for seen, value in row.items() if seen != task]
            fwt = [before[seen] - initial[seen] for seen in row if seen in before]
            results.append(dict(phase=phase, task=task, start=begin, t_env=runner.t_env,
                                checkpoint=str(checkpoint.relative_to(out)), win_rates=row,
                                acc_percent=100 * np.mean(list(row.values())),
                                bwt_pp=100 * np.mean(bwt) if bwt else None,
                                fwt_pp=100 * np.mean(fwt) if fwt else None))
            metrics.retention(phase, task, runner.t_env, results[-1])
            if continual is not None and task_update:
                metrics.record("Mechanism", phase, task, runner.t_env,
                               scalar_diagnostics(task_update), event="continual_task_end")
            if phase + 1 < len(stages):
                next_task = stages[phase + 1]["task"]
                if next_task not in row:
                    before[next_task] = evaluate(reference, next_task, "next_unseen")
            base.write(out / "retention.json", dict(stages=results, initial_reference=initial,
                                                   before_first_training=before))
            if pair_ablation:
                if phase + 1 < stop_phase:
                    prepare_shared_pair_pool(phase)
            elif fixed_reference:
                if phase + 1 < stop_phase:
                    attach_fixed_reference_pool(phase)
            elif preference is not None and method == "tkpr_cpr":
                status("updating_references")
                if not any(pool["task"] == task for pool in preference.history.values()):
                    preference.history[phase] = collect_memory(
                        args, spec, expected_layout, reference, checkpoint, task, phase, settings, out)
                for pool_phase, pool in preference.history.items():
                    if pool["task"] == task:
                        continue
                    historical_task = pool["task"]
                    historical_best = max(result["win_rates"][historical_task] for result in results[:-1]
                                          if historical_task in result["win_rates"])
                    update = update_cpr_pool(mac, pool, augmented, groups, protocol[method], phase,
                                             row[historical_task], historical_best,
                                             str(checkpoint.relative_to(out) / "agent.th"),
                                             chunk_size=settings["batch_episodes"])
                    if update["task_gate_passed"]:
                        History.save(PreferenceHistory.phase_path(out, pool_phase) / "success.th", pool)
                    base.append(out / "tkpr_cpr_updates.jsonl", update)
            elif preference is not None and protocol.get("igapr_fixed_starts"):
                status("updating_fixed_starts")
                if not any(pool["task"] == task for pool in preference.history.values()):
                    preference.history[phase] = dict(task=task, phase=phase, layout=expected_layout,
                                                     starts=[], episodes=[])
                with isolated_rollouts():
                    for pool_phase, pool in preference.history.items():
                        def open_runner(block_seed, q_steps):
                            return greedy_runner(args, spec, expected_layout, reference,
                                                 pool["task"], block_seed, q_steps=q_steps)

                        def record(memory_runner, batch, start, q_steps):
                            episode = pack_episode(
                                batch, memory_runner.t, seed=start["seed"], index=start["index"],
                                start_id=start["digest"], won=True, reference_phase=phase,
                                reference_q_phase=phase,
                                reference_checkpoint=str(checkpoint.relative_to(out) / "agent.th"))
                            return reference_record(memory_runner, batch, episode, q_steps=q_steps)

                        summary = update_fixed_starts(
                            pool, phase, [(seed + offset) % 2**31 for offset in settings["seed_offsets"]],
                            protocol["igapr_fixed_starts"], settings["attempts_per_seed"],
                            open_runner, record)
                        path = PreferenceHistory.phase_path(out, pool_phase)
                        History.save(path / "success.th", pool)
                        base.write(path / "summary.json", summary)
                        base.append(out / "igapr_fixed_starts.jsonl", summary)
            elif preference is not None and cpr_simple:
                status("updating_references")
                if not any(pool["task"] == task for pool in preference.history.values()):
                    if settings.get("episode_selection") == "td_top_return":
                        pool = collect_from_buffer(
                            mac, augmented, groups, stage_buffer, task, phase,
                            str(checkpoint.relative_to(out) / "agent.th"), settings, out, layout=expected_layout,
                        )
                    else:
                        pool = collect_memory(args, spec, expected_layout, reference, checkpoint,
                                              task, phase, settings, out)
                    if validation:
                        seed_reference_pool(pool, reference, checkpoint / "agent.th", phase, "new_pool")
                    else:
                        initialize_simple_pool(pool, row[task])
                    preference.history[phase] = pool
                    History.save(PreferenceHistory.phase_path(out, phase) / "success.th", pool)
                    base.append(out / "own_policy_memory.jsonl", dict(task=task, pool_phase=phase,
                                collection_phase=phase, successful=len(pool["episodes"]),
                                reference_win_rate=pool["reference_win_rate"], reference_checkpoint=pool["reference_checkpoint"],
                                reused_own_A_prefix=False))

                def refresh_score(old_task):
                    if not validation:
                        return row[old_task]
                    return validate_reference(reference, old_task, "refresh", checkpoint / "agent.th", phase)

                refresh_history(mac, preference.history, phase, str(checkpoint.relative_to(out) / "agent.th"),
                                out, method, settings["batch_episodes"], validation["comparison"] if validation else "gt",
                                refresh_score, lambda _: (augmented, groups))
            elif preference is not None and method == "tkpr_refresh":
                status("collecting_memory")
                seen_tasks = dict.fromkeys(stage["task"] for stage in stages[:phase + 1])
                for memory_task in seen_tasks:
                    existing = next((pool for pool in preference.history.values()
                                     if pool["task"] == memory_task), None)
                    target = (settings["refresh_success_episodes"] if existing is not None
                              else settings["success_episodes"])
                    new_pool = collect_memory(args, spec, expected_layout, reference, checkpoint,
                                              memory_task, phase, settings, out, target=target,
                                              persist=existing is None)
                    if existing is None:
                        preference.history[phase] = new_pool
                        update = dict(old_count=0, new_count=len(new_pool["episodes"]), replaced=0,
                                      final_size=len(new_pool["episodes"]), phase=phase)
                    else:
                        update = preference.history.refresh(memory_task, new_pool["episodes"],
                                                            settings["success_episodes"], refresh_rng)
                        if update["new_count"]:
                            History.save(PreferenceHistory.phase_path(out, update["phase"]) / "success.th",
                                         preference.history[update["phase"]])
                    base.append(out / "tkpr_refresh_memory_updates.jsonl",
                                dict(task=memory_task, update_phase=phase, **update))
            elif preference is not None and (protocol.get("pair_ablation_experiment") != "tc_coverage" or phase + 1 < stop_phase):
                status("collecting_memory")
                if settings.get("episode_selection") == "td_top_return" and not aspr_group and method not in (*ASPR_MAX_METHODS, "aspr_preference"):
                    pool = collect_from_buffer(
                        mac, augmented, groups, stage_buffer, task, phase,
                        str(checkpoint.relative_to(out) / "agent.th"), settings, out, layout=expected_layout,
                    )
                else:
                    pool = collect_memory(args, spec, expected_layout, reference, checkpoint,
                                          task, phase, settings, out, protocol[method] if aspr_group else None)
                preference.history[phase] = pool
                if aspr_group:
                    export_group_results(out, preference.history, augmented, groups,
                                         protocol[method]["group_count"], method)
                if probe_records:
                    try:
                        if aspr_group:
                            labeled = label_group_memory([item[0] for item in probe_records], augmented, groups,
                                                         protocol[method]["group_count"],
                                                         protocol[method]["q_scale_floor"])
                        else:
                            labeled, _ = label_records(probe_records, pool["delta"])
                        probe = dict(task=task, source_phase=phase, delta=pool.get("delta"), episodes=labeled)
                        probes.save(PreferenceHistory.phase_path(out, phase) / "probe.th", probe)
                        probes[phase] = probe
                    except Exception:
                        probe_error(task, traceback.format_exc())
                for probe in probes.values():
                    try:
                        with th.no_grad():
                            if aspr or aspr_group:
                                _, _, stats = preference.task_loss(mac, probe, probe["episodes"])
                            else:
                                probe_batch, good = batch_episodes(probe["episodes"], augmented, groups, args.device)
                                _, _, stats = preference_loss(mac, probe_batch, good, settings["margin"])
                        row_metrics = dict(
                            phase=phase, t_env=runner.t_env, task=probe["task"],
                            source_phase=probe["source_phase"], delta=probe["delta"],
                            episodes=len(probe["episodes"]), win_rate=row[probe["task"]],
                            **preference.statistics(stats.cpu().tolist()))
                        base.append(out / f"{update_log}_probes.jsonl", row_metrics)
                        if method == "action_set_preference":
                            base.append(out / "action_set_probes.jsonl", row_metrics)
                        metrics.preference(row_metrics, event="fixed_probe")
                    except Exception:
                        probe_error(probe["task"], traceback.format_exc())
            stage_buffer = None
            if role == "pair-reference" and phase == 0:
                save_fork_state()
            if full_shared:
                inventory = (preference.history if preference is not None else
                             {0: History.load(PreferenceHistory.phase_path(out, 0) / "success.th")})
                base.append(out / "memory_inventory.jsonl", dict(
                    phase=phase, task=task, t_env=runner.t_env,
                    pools={pool["task"]: len(pool["episodes"]) for pool in inventory.values()}))
                base.append(out / "phase_execution.jsonl", dict(
                    phase=phase, task=task, start=begin, t_env=runner.t_env,
                    actual_steps=runner.t_env - begin, train_updates=updates - phase_initial_updates,
                    train_episodes=episode - phase_initial_episodes, replay_task_episodes=replay_counts,
                    elapsed_seconds=perf_counter() - phase_started))
        if role in ("prefix", "shared-prefix"):
            save_fork_state()
        elif full_shared and role == "shared-branch":
            save_fork_state()
        if aspr_group and preference is not None:
            export_group_results(out, preference.history, augmented, groups,
                                 protocol[method]["group_count"], method)
        status("completed")
    except BaseException:
        status("failed", error=traceback.format_exc())
        raise
    finally:
        runner.close_env()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int)
    mode.add_argument("--evaluate-run", type=Path)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--preference-role", choices=FORK_ROLES)
    parser.add_argument("--capture-timing", action="store_true")
    parser.add_argument("--parent", type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    out = Path(os.environ["MARL_RUN_DIR"])
    protocol = base.PROTOCOL
    protocol = validate(protocol, protocol["algorithm"], protocol["method"])
    th.set_num_threads(1)
    logging.basicConfig(level=logging.INFO)
    if args.evaluate_run:
        evaluate_final(args.evaluate_run, out, args.episodes, protocol)
    else:
        train_sequence(protocol, args.seed, out, role=args.preference_role, parent=args.parent,
                       capture_timing=args.capture_timing)


if __name__ == "__main__":
    main()

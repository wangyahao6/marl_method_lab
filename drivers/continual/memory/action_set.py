"""SMACv2 preference episode labels, collection and prefix memory restoration."""
from time import perf_counter

import torch as th
from common.records import append, write
from learners.action_set_preference import (
    batch_episodes, decision_masks, reference_gaps, set_counts, set_statistics, unroll,
)
from learners.ranking_preference import group_diagnostics, group_old_q
from action_set_protocol import ASPR_MAX_METHODS, CPR_SIMPLE_METHODS, HISTORY_RANK_METHODS, SELECTED_METHODS
from action_set_rollouts import augmented_scheme, greedy_runner
from drivers.continual.memory import History, PreferenceHistory
from drivers.continual.memory.collection import collect_wins, store_reference_q
from drivers.continual.memory.cpr import initialize_pool as initialize_cpr_pool
from drivers.continual.memory.episodes import preference_episode_id


def reference_record(runner, batch, episode, *, q_steps=None, label_action_sets=False, store_old_q=False):
    if q_steps is not None:
        store_reference_q(episode, q_steps)
        old_q = episode["data"]["old_q_values"]
        if not label_action_sets:
            return episode
        q = old_q[None, :-1]
    batch = batch[:, :runner.t + 1]
    if q_steps is None and store_old_q:
        old_q = unroll(runner.mac, batch, runner.t + 1)
        episode["data"]["old_q_values"] = old_q[0].to(dtype=th.float32)
        q = old_q[:, :-1]
    elif q_steps is None:
        q = unroll(runner.mac, batch, runner.t)
    _, decision = decision_masks(batch)
    return episode, reference_gaps(batch, q)[0], decision[0]


def label_records(records, delta, candidates=()):
    counts = {value: th.zeros(4, dtype=th.long) for value in candidates}
    episodes = []
    for episode, gaps, decision in records:
        legal = episode["data"]["avail_actions"][:-1].bool()
        eligible = legal & decision.unsqueeze(-1)
        good = eligible & (gaps <= delta)
        if (decision & ~good.any(dim=-1)).any():
            raise ValueError(f"empty reference good set, seed {episode['seed']}, episode {episode['index']}")
        final = th.zeros_like(good[:1])
        episodes.append(dict(episode, good_mask=th.cat((good, final), dim=0)))
        for value in candidates:
            counts[value] += set_counts(legal, decision, eligible & (gaps <= value))
    return episodes, [dict(delta=value, **set_statistics(*count.tolist()))
                      for value, count in counts.items()]


def calibrate_delta(records, settings, task):
    second_gaps = []
    for _, gaps, decision in records:
        gap = gaps.topk(2, largest=False, dim=-1).values[..., 1]
        second_gaps.append(gap[decision & gap.isfinite()])
    values = th.cat(second_gaps) if second_gaps else th.empty(0)
    levels = [0.1, 0.25, 0.5, 0.75, 0.9]
    quantiles = th.quantile(values, th.tensor(levels)).tolist() if values.numel() else [None] * len(levels)
    explicit = settings["delta_by_task"].get(task)
    requested = settings["second_gap_quantile"]
    if explicit is not None:
        delta, source = explicit, "configured"
    elif values.numel():
        delta, source = th.quantile(values, requested).item(), "second_gap_quantile"
    else:
        delta, source = 0.0, "no_two_action_decisions"
    return delta, dict(source=source, requested_quantile=requested, decision_states=values.numel(),
                       quantiles=dict(zip(map(str, levels), quantiles)))


def label_successful_memory(records, settings, task):
    delta, calibration = calibrate_delta(records, settings, task)
    candidates = list(dict.fromkeys([delta, *settings["delta_candidates_by_task"].get(task, [])]))
    episodes, statistics = label_records(records, delta, candidates)
    return episodes, dict(delta=delta), dict(calibration=calibration, candidates=statistics)


def restore_aspr_shared_memory(history, parent, phases, settings, scheme, groups, out):
    history.restore_success(parent, phases, require_old_q=True)
    for phase in phases:
        pool = history[phase]
        records = []
        for episode in pool["episodes"]:
            batch, _ = batch_episodes([episode], scheme, groups, "cpu", include_good=False, include_old_q=True)
            q = batch["old_q_values"]
            if q.shape != batch["avail_actions"].shape:
                raise ValueError("historical Q values do not align with avail_actions")
            _, decision = decision_masks(batch)
            records.append((episode, reference_gaps(batch, q[:, :-1])[0], decision[0]))
        episodes, labels, diagnostics = label_successful_memory(records, settings, pool["task"])
        history[phase] = dict(pool, episodes=episodes, **labels)
        path = history.phase_path(out, phase)
        path.mkdir(parents=True, exist_ok=False)
        history.save(path / "success.th", history[phase])
        write(path / "summary.json", dict(task=pool["task"], phase=phase,
                   source_pool=str(history.phase_path(parent, phase) / "success.th"),
                   reference_checkpoint=pool["reference_checkpoint"], stored_wins=len(episodes),
                   **labels, **diagnostics))


def label_group_memory(episodes, scheme, groups, group_count, q_scale_floor):
    labeled = []
    for episode in episodes:
        batch, _ = batch_episodes([episode], scheme, groups, "cpu", include_good=False, include_old_q=True)
        q = batch["old_q_values"]
        if q.shape != batch["avail_actions"].shape:
            raise ValueError("historical Q values do not align with avail_actions")
        legal, decisions = decision_masks(batch)
        ids = group_old_q(q[:, :-1], legal, decisions, group_count, q_scale_floor)[0]
        final = th.full_like(q[0, -1:], -1, dtype=th.long)
        labeled.append(dict(episode, group_ids=th.cat((ids, final), dim=0)))
    return labeled


def restore_group_shared_memory(history, parent, phases, scheme, groups, ranking, out):
    history.restore_success(parent, phases, require_old_q=True)
    for phase in phases:
        pool = history[phase]
        episodes = label_group_memory(pool["episodes"], scheme, groups,
                                      ranking["group_count"], ranking["q_scale_floor"])
        history[phase] = dict(pool, episodes=episodes)
        path = history.phase_path(out, phase)
        path.mkdir(parents=True, exist_ok=False)
        history.save(path / "success.th", history[phase])
        write(path / "summary.json", dict(task=pool["task"], phase=phase,
                   source_pool=str(history.phase_path(parent, phase) / "success.th"),
                   reference_checkpoint=pool["reference_checkpoint"], stored_wins=len(episodes),
                   **group_diagnostics(episodes, scheme, groups, ranking["group_count"])))


def collect_memory(args, spec, expected_layout, reference, checkpoint, task, phase, settings, out,
                   ranking=None, *, target=None, persist=True):
    start = perf_counter()
    target = settings["success_episodes"] if target is None else target
    label_action_sets = args.method in (*ASPR_MAX_METHODS, "aspr_preference")

    def open_runner(seed, q_steps):
        return greedy_runner(args, spec, expected_layout, reference, task, seed, q_steps=q_steps)

    def record(runner, batch, episode, q_steps):
        return reference_record(runner, batch, episode, q_steps=q_steps, label_action_sets=label_action_sets)

    successful, failed, blocks = collect_wins(args.seed, settings, target, open_runner, record,
                                              capture_q=args.method in HISTORY_RANK_METHODS)
    if args.method in SELECTED_METHODS:
        for episode in successful:
            episode["episode_id"] = preference_episode_id(task, episode)
    labels, diagnostics = {}, {}
    if label_action_sets:
        successful, labels, diagnostics = label_successful_memory(successful, settings, task)
    if ranking is not None and "group_count" in ranking:
        successful = label_group_memory(successful, augmented_scheme(spec), spec[1],
                                        ranking["group_count"], ranking["q_scale_floor"])
        diagnostics = group_diagnostics(successful, augmented_scheme(spec), spec[1], ranking["group_count"])
    try:
        checkpoint_path = str(checkpoint.relative_to(out) / "agent.th")
    except ValueError:
        checkpoint_path = str(checkpoint / "agent.th")
    if args.method == "tkpr_refresh":
        for episode in successful:
            episode["reference_phase"] = phase
            episode["reference_checkpoint"] = checkpoint_path
        pool = dict(task=task, phase=phase, layout=expected_layout, episodes=successful, **labels)
    else:
        pool = dict(task=task, phase=phase, layout=expected_layout,
                    reference_checkpoint=checkpoint_path, episodes=successful, **labels)
    if args.method == "tkpr_cpr":
        initialize_cpr_pool(pool)
    if persist:
        path = PreferenceHistory.phase_path(out, phase)
        path.mkdir(parents=True, exist_ok=False)
        History.save(path / "success.th", pool)
        History.save(path / "failure.th", dict(task=task, phase=phase, episodes=failed))
        write(path / "summary.json", dict(
            task=task, phase=phase, reference_checkpoint=checkpoint_path,
            requested_wins=target, stored_wins=len(successful), shortfall=target - len(successful),
            failed=len(failed), blocks=blocks, collection_seconds=perf_counter() - start,
            **labels, **diagnostics))
    if (getattr(args, "full_shared_prefix", False) or getattr(args, "own_policy_history", False)
            or args.method in CPR_SIMPLE_METHODS):
        append(out / "memory_collection.jsonl", dict(
            phase=phase, task=task, collection_kind="initial" if persist else "refresh",
            requested_wins=target, successful=len(successful), failed=len(failed),
            blocks=blocks, collection_seconds=perf_counter() - start))
    return pool

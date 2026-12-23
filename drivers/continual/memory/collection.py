"""Shared trajectory collection (rollout and zero-extra-rollout TD buffer) for continual drivers."""
from time import perf_counter

import numpy as np
import torch as th

from common.evaluation import isolated_rollouts
from common.records import append, write
from drivers.continual.memory import History, PreferenceHistory
from drivers.continual.memory.episodes import pack_episode

from common.pear import DEFAULT_TD_RETURN_WINDOW, EPISODE_SELECTIONS, validate_episode_selection


def store_reference_q(episode, q_steps):
    old_q = th.stack(q_steps)
    if old_q.shape != episode["data"]["avail_actions"].shape:
        raise ValueError("Collected Q values do not align with the stored episode")
    episode["data"]["old_q_values"] = old_q
    return episode


def collect_wins(seed_base, settings, target, open_runner, record, *, capture_q=True):
    successful, failed, blocks = [], [], []
    offsets = settings["seed_offsets"]
    episode_selection = settings.get("episode_selection", "win_only")
    q_steps = [] if capture_q else None
    with isolated_rollouts():
        for block, offset in enumerate(offsets):
            seed = (seed_base + offset) % 2**31
            quota = (target * (block + 1) + len(offsets) - 1) // len(offsets)
            wins = attempts = 0
            with open_runner(seed, q_steps) as runner:
                # Give each seed block at least one rollout, even for very small targets.
                for index in range(settings["attempts_per_seed"]):
                    if index and len(successful) >= quota:
                        break
                    if q_steps is not None:
                        q_steps.clear()
                    batch = runner.run(test_mode=True)
                    won = bool(runner.last_episode_info.get("battle_won", False))
                    episode = pack_episode(batch, runner.t, seed=seed, index=index, won=won)
                    attempts += 1
                    if won:
                        wins += 1
                    if episode_selection == "win_only" and not won:
                        failed.append(episode)
                        continue
                    if episode_selection == "failure_only" and won:
                        continue
                    if len(successful) >= target:
                        if not won:
                            failed.append(episode)
                        continue
                    successful.append(record(runner, batch, episode, q_steps))
            blocks.append(dict(seed=seed, attempts=attempts, wins=wins))
    return successful, failed, blocks


def collect_from_buffer(mac, scheme, groups, buffer, task, phase, checkpoint_path, settings, out,
                        *, layout=None, target=None, persist=True, log_collection=True):
    """Select top-return complete episodes from the stage-end TD buffer with zero extra rollouts."""
    from learners.action_set_preference import batch_episodes, unroll

    start = perf_counter()
    target = settings["success_episodes"] if target is None else target
    episode_selection = settings.get("episode_selection", "td_top_return")
    window = settings.get("td_return_window")
    n = buffer.episodes_in_buffer
    idx = buffer.buffer_index
    order = [(idx + i) % n for i in range(n)] if n == buffer.buffer_size else list(range(n))
    candidates = order[-window:] if (window is not None and window < len(order)) else order
    transition = buffer.data.transition_data
    filled_all = transition["filled"]
    reward_all = transition["reward"]
    scored = []
    for recency, slot in enumerate(candidates):
        filled = filled_all[slot, :, 0].bool()
        length = int(filled.sum().item()) - 1
        if length <= 0:
            continue
        ep_return = float(reward_all[slot, :length, 0].sum().item())
        scored.append((ep_return, recency, slot, length))
    # Sort by cumulative episode return descending, breaking ties by most recent episode.
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    chosen = scored[:target]
    episodes = []
    for rank, (ep_return, recency, slot, length) in enumerate(chosen):
        data = {key: value[slot, :length + 1].detach().cpu().clone() for key, value in transition.items()}
        episodes.append(dict(
            source="td_replay_buffer",
            buffer_slot=slot,
            recency_rank=recency,
            return_rank=rank,
            episode_return=ep_return,
            won=None,
            length=length,
            data=data,
        ))
    was_training = mac.agent.training
    mac.agent.eval()
    chunk_size = settings["batch_episodes"]
    try:
        with th.no_grad():
            for offset in range(0, len(episodes), chunk_size):
                chunk = episodes[offset:offset + chunk_size]
                batch, _ = batch_episodes(chunk, scheme, groups, mac.args.device,
                                          pool=dict(layout=layout) if layout is not None else None,
                                          include_good=False, include_old_q=False)
                current = unroll(mac, batch, batch.max_seq_length)
                for i, ep in enumerate(chunk):
                    steps = ep["length"] + 1
                    ep["data"]["old_q_values"] = current[i, :steps].detach().to(device="cpu", dtype=th.float32).clone()
    finally:
        if was_training:
            mac.agent.train()
    pool = dict(
        task=task, phase=phase, reference_checkpoint=checkpoint_path,
        episode_selection=episode_selection, memory_source="td_replay_buffer",
        td_return_window=window, episodes=episodes,
    )
    if layout is not None:
        pool["layout"] = layout
    selected_returns = [ep["episode_return"] for ep in episodes]
    return_stats = dict(
        min=min(selected_returns) if selected_returns else None,
        median=float(np.median(selected_returns)) if selected_returns else None,
        max=max(selected_returns) if selected_returns else None,
        mean=float(np.mean(selected_returns)) if selected_returns else None,
    )
    elapsed = perf_counter() - start
    if persist:
        path = PreferenceHistory.phase_path(out, phase)
        path.mkdir(parents=True, exist_ok=True)
        History.save(path / "success.th", pool)
        History.save(path / "failure.th", dict(task=task, phase=phase, episodes=[]))
        summary = dict(
            task=task, phase=phase, reference_checkpoint=checkpoint_path,
            episode_selection=episode_selection, memory_source="td_replay_buffer",
            extra_rollout_episodes=0,
            buffer_episodes=n, candidate_episodes=len(scored), td_return_window=window,
            requested_episodes=target, stored_episodes=len(episodes),
            shortfall=target - len(episodes),
            selected_return_stats=return_stats,
            collection_seconds=elapsed,
        )
        if layout is not None:
            summary["layout"] = layout
        write(path / "summary.json", summary)
    if log_collection:
        append(out / "memory_collection.jsonl", dict(
            phase=phase, task=task, collection_kind="initial_td_buffer" if persist else "refresh_td_buffer",
            episode_selection=episode_selection, memory_source="td_replay_buffer",
            extra_rollout_episodes=0,
            buffer_episodes=n, candidate_episodes=len(scored), td_return_window=window,
            requested_episodes=target, successful=len(episodes), stored_episodes=len(episodes),
            selected_return_stats=return_stats,
            collection_seconds=elapsed,
        ))
    return pool

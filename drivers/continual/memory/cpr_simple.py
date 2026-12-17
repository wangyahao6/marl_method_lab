"""Task-win gate and full Q replacement on immutable successful episodes."""
from time import perf_counter

import torch as th

from learners.action_set_preference import batch_episodes, decision_masks, unroll


def initialize_pool(pool, initial_win_rate):
    pool.setdefault('collection_phase', pool['phase'])
    pool.setdefault('reference_win_rate', initial_win_rate)
    pool.setdefault('best_win_rate', initial_win_rate)
    pool.setdefault('q_update_count', 0)
    pool.setdefault('reference_q_phase', pool.get('collection_phase', pool['phase']))
    pool.setdefault('reference_q_checkpoint', pool['reference_checkpoint'])
    pool['reference_checkpoint_role'] = 'original_collection_only'
    for ep in pool['episodes']:
        q = ep['data']['old_q_values']
        if q.shape != ep['data']['avail_actions'].shape:
            raise ValueError('CPR-Simple Q must align with complete episode time/agent/action axes')
        if 'original_q_values' not in ep:
            ep['original_q_values'] = q.clone()
        ep.setdefault('reference_phase', pool['collection_phase'])
        ep.setdefault('reference_checkpoint', pool['reference_checkpoint'])
        ep.setdefault('reference_q_phase', pool['reference_q_phase'])
    return pool


def initialize_validation(pool, win_rate, seeds, episodes_per_seed):
    """Anchor the current reference Q on the independent validation block."""
    initialize_pool(pool, win_rate)
    pool["reference_validation"] = dict(seeds=list(seeds), episodes_per_seed=episodes_per_seed)
    pool["reference_win_rate"] = win_rate
    pool["best_win_rate"] = win_rate


@th.no_grad()
def update_pool(mac, pool, scheme, groups, phase, current_win_rate, checkpoint, *, chunk_size=8, comparison="gt"):
    start = perf_counter()
    previous = pool['best_win_rate']
    if comparison not in ("gt", "ge"):
        raise ValueError("comparison must be gt or ge")
    gate = bool(pool["episodes"]) and (
        current_win_rate > previous or (comparison == "ge" and current_win_rate == previous)
    )
    decisions_count = changed_count = q_vectors = 0
    if gate:
        for offset in range(0, len(pool['episodes']), chunk_size):
            episodes = pool['episodes'][offset:offset + chunk_size]
            batch, _ = batch_episodes(episodes, scheme, groups, mac.args.device,
                                      include_good=False, include_old_q=True)
            legal, decisions = decision_masks(batch)
            eligible = decisions & (legal.sum(-1) >= 2)
            # Include each episode's last bootstrap observation; exclude only batch padding on copy.
            current = unroll(mac, batch, batch.max_seq_length)
            old_top = batch['old_q_values'][:, :-1].masked_fill(~legal, -th.inf).argmax(-1)
            new_top = current[:, :-1].masked_fill(~legal, -th.inf).argmax(-1)
            decisions_count += int(eligible.sum())
            changed_count += int(((old_top != new_top) & eligible).sum())
            for i, ep in enumerate(episodes):
                old_q = ep['data']['old_q_values']
                steps = old_q.shape[0]
                old_q.copy_(current[i, :steps].to(device=old_q.device, dtype=old_q.dtype))
                ep['reference_q_phase'] = phase
                q_vectors += old_q.shape[0] * old_q.shape[1]
        pool['best_win_rate'] = current_win_rate
        pool['q_update_count'] += 1
        pool['reference_q_phase'] = phase
        pool['reference_q_checkpoint'] = checkpoint
    return dict(task=pool['task'], pool_phase=pool['phase'], phase=phase,
                current_win_rate=current_win_rate, previous_best_win_rate=previous,
                best_win_rate=pool['best_win_rate'], gate_passed=gate, comparison=comparison,
                tied=current_win_rate == previous,
                q_update_count=pool['q_update_count'], reevaluated_episodes=len(pool['episodes']) if gate else 0,
                q_vectors_updated=q_vectors, decision_states=decisions_count if gate else None,
                top1_changed_states=changed_count if gate else None,
                top1_change_rate=changed_count / decisions_count if decisions_count else None,
                reference_q_phase=pool['reference_q_phase'], reference_q_checkpoint=pool['reference_q_checkpoint'],
                reevaluation_seconds=perf_counter() - start)


def refresh_history(mac, history, phase, checkpoint, out, method, chunk_size, comparison,
                    score_for_task, layout_for_task):
    """Refresh each older pool with its own task layout, preserving iteration order."""
    from common.records import append
    from drivers.continual.memory import History, PreferenceHistory

    for pool_phase, pool in history.items():
        if pool_phase == phase:
            continue
        task = pool["task"]
        rate = score_for_task(task)
        scheme, groups = layout_for_task(task)
        update = update_pool(mac, pool, scheme, groups, phase, rate, checkpoint,
                             chunk_size=chunk_size, comparison=comparison)
        if update["gate_passed"]:
            History.save(PreferenceHistory.phase_path(out, pool_phase) / "success.th", pool)
        append(out / f"{method}_q_updates.jsonl", update)

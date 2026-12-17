"""Shared seed quotas and historical Q collection for both SMAC drivers."""
import torch as th

from common.evaluation import isolated_rollouts
from drivers.continual.memory.episodes import pack_episode


def store_reference_q(episode, q_steps):
    old_q = th.stack(q_steps)
    if old_q.shape != episode["data"]["avail_actions"].shape:
        raise ValueError("Collected Q values do not align with the stored episode")
    episode["data"]["old_q_values"] = old_q
    return episode


def collect_wins(seed_base, settings, target, open_runner, record, *, capture_q=True):
    successful, failed, blocks = [], [], []
    offsets = settings["seed_offsets"]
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
                    if not won:
                        failed.append(episode)
                        continue
                    wins += 1
                    if len(successful) >= target:
                        continue
                    successful.append(record(runner, batch, episode, q_steps))
            blocks.append(dict(seed=seed, attempts=attempts, wins=wins))
    return successful, failed, blocks

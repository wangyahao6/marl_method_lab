"""Complete-episode snapshots shared by the continual-learning baselines.

A-GEM and the importance estimators replay whole episodes rather than
independent transitions because the shared VDN agent is recurrent: the GRU
hidden state carries information across timesteps and must be unrolled from
the episode start.  Every stored episode keeps the original transition fields
(obs, state, actions, reward, terminated, filled, ...) so the same masked TD
objective used by the trainer can be evaluated on it.
"""
from types import SimpleNamespace

import torch as th
from torch.nn.utils.rnn import pad_sequence

from components.episode_buffer import EpisodeBatch
from memory.episodes import pack_episode


def episode_length(filled_row):
    """Number of real transitions in a ``filled`` row; the extra row bootstraps."""
    return int(filled_row.sum().item())


def pack_buffer_episodes(buffer, count, rng):
    """Uniformly sample up to ``count`` complete episodes from an FT TD buffer.

    The buffer may be a plain ``ReplayBuffer`` or the ``TaskReplayBuffer`` used
    by ``replay_on_switch: ft``.  In FT mode only the current task owns data,
    and ``episodes_in_buffer`` counts the occupied slots starting at slot 0
    (all slots once the circular buffer is full).
    """
    available = int(getattr(buffer, "episodes_in_buffer", 0))
    if available <= 0 or count <= 0:
        return []
    mode = getattr(buffer, "mode", "ft")
    if mode != "ft":
        raise ValueError("continual methods need the FT TD buffer, not task-balanced ER")
    count = min(int(count), available)
    indices = rng.choice(available, size=count, replace=False)
    filled = buffer["filled"]  # [capacity, max_seq+1, 1]
    episodes = []
    for index in indices:
        length = episode_length(filled[int(index)])
        one = buffer[int(index)]
        episodes.append(pack_episode(one, length))
    return episodes


def batch_from_episodes(episodes, scheme, groups, device):
    """Rebuild a padded ``EpisodeBatch`` (all stored fields) from packed episodes."""
    if not episodes:
        raise ValueError("cannot build a batch from an empty episode list")
    keys = list(episodes[0]["data"].keys())
    missing = [key for key in keys if key not in scheme]
    if missing:
        raise ValueError(f"episode fields missing from the current scheme: {missing}")
    batch_scheme = {key: scheme[key] for key in keys}
    data = {key: pad_sequence([episode["data"][key] for episode in episodes],
                              batch_first=True).to(device)
            for key in keys}
    steps = data[keys[0]].shape[1]
    return EpisodeBatch(batch_scheme, groups, len(episodes), steps,
                        data=SimpleNamespace(transition_data=data, episode_data={}),
                        device=device)


def agent_parameters(learner):
    return [(name, parameter) for name, parameter in learner.mac.agent.named_parameters()
            if parameter.requires_grad]


def empty_like_parameters(learner, device=None):
    target = device if device is not None else learner.mac.agent.fc2.weight.device
    return {name: th.zeros_like(parameter, device=target)
            for name, parameter in learner.mac.agent.named_parameters()
            if parameter.requires_grad}
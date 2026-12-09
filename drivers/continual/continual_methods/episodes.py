"""Complete-episode snapshots shared by the continual-learning baselines.

A-GEM and the importance estimators replay whole episodes rather than
independent transitions because the shared VDN agent is recurrent: the GRU
hidden state carries information across timesteps and must be unrolled from
the episode start.  Every stored episode keeps the original transition fields
(obs, state, actions, reward, terminated, filled, ...) so the same masked TD
objective used by the trainer can be evaluated on it.

Runner convention (``src/runners/episode_runner.py``)
-----------------------------------------------------
For an episode with ``T`` executed actions the runner stores ``T + 1`` states
and marks ``filled = 1`` on all of them:

* rows ``0 .. T-1`` are decision transitions and carry reward / terminated /
  the executed action;
* row ``T`` is the final bootstrap state written by ``last_data``; it carries
  obs, state and avail_actions (plus a selected but unused action) and is
  *not* a decision transition.

Therefore ``filled.sum() == T + 1`` while the real decision length is ``T``.
Everything in this module stores ``T`` as ``episode["length"]`` and keeps the
``T + 1`` state rows; :func:`batch_from_episodes` clears the bootstrap row from
the ``filled`` decision mask so the training-style ``filled[:, :-1]`` / masked
TD objective cannot treat it as a new transition.  The bootstrap observation
itself is kept because it is the TD target input for decision ``T - 1``.
"""
from types import SimpleNamespace

import torch as th
from torch.nn.utils.rnn import pad_sequence

from components.episode_buffer import EpisodeBatch
from memory.episodes import pack_episode


def decision_length(filled_row):
    """Number of real decision transitions ``T`` for a runner ``filled`` row.

    The runner marks the final bootstrap state as filled too, so
    ``T = filled.sum() - 1``; an empty row returns 0.
    """
    return max(int(filled_row.sum().item()) - 1, 0)


def packet_decision_length(episode):
    """Decision length for a packed episode (``length`` is authoritative)."""
    if "length" in episode:
        return max(int(episode["length"]), 0)
    return decision_length(episode["data"]["filled"].view(-1))


def pack_buffer_episodes(buffer, count, rng):
    """Uniformly sample up to ``count`` complete episodes from an FT TD buffer.

    The buffer may be a plain ``ReplayBuffer`` or the ``TaskReplayBuffer`` used
    by ``replay_on_switch: ft``.  In FT mode only the current task owns data,
    and ``episodes_in_buffer`` counts the occupied slots starting at slot 0
    (all slots once the circular buffer is full).

    Packed episodes contain ``T`` decision transitions and the trailing
    bootstrap state (``T + 1`` state rows in total).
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
        # The runner's bootstrap row is one extra filled row; the real actions
        # executed in the episode are the remaining rows.
        length = decision_length(filled[int(index)])
        one = buffer[int(index)]
        episodes.append(pack_episode(one, length))  # keeps T + 1 state rows
    return episodes


def batch_from_episodes(episodes, scheme, groups, device):
    """Rebuild a padded ``EpisodeBatch`` (all stored fields) from packed episodes.

    Serialized episodes keep the runner's filled flag on the bootstrap row.
    The rebuilt batch clears filled at ``t >= decision_length`` per row, so a
    variable-length/truncated batch never counts the bootstrap row as another
    decision transition, while its obs/state/avail_actions remain available for
    the previous transition's TD target.
    """
    if not episodes:
        raise ValueError("cannot build a batch from an empty episode list")
    lengths = [packet_decision_length(episode) for episode in episodes]
    for length, episode in zip(lengths, episodes):
        data = episode.get("data")
        if not isinstance(data, dict) or "filled" not in data:
            raise ValueError("packed episode is missing transition data")
        if len(data["filled"]) != length + 1:
            raise ValueError("packed episode length does not match its T+1 state rows")
    keys = list(episodes[0]["data"].keys())
    missing = [key for key in keys if key not in scheme]
    if missing:
        raise ValueError(f"episode fields missing from the current scheme: {missing}")
    batch_scheme = {key: scheme[key] for key in keys}
    data = {key: pad_sequence([episode["data"][key] for episode in episodes],
                              batch_first=True).to(device)
            for key in keys}
    steps = data[keys[0]].shape[1]
    filled = data.get("filled")
    if filled is not None:
        if filled.dim() == 3:
            filled = filled.squeeze(-1)
        for index, length in enumerate(lengths):
            if length < steps:
                filled[index, length:] = 0
        data["filled"] = filled.unsqueeze(-1)
    batch = EpisodeBatch(batch_scheme, groups, len(episodes), steps,
                         data=SimpleNamespace(transition_data=data, episode_data={}),
                         device=device)
    batch.episode_decision_lengths = lengths
    return batch


def agent_parameters(learner):
    return [(name, parameter) for name, parameter in learner.mac.agent.named_parameters()
            if parameter.requires_grad]


def empty_like_parameters(learner, device=None):
    target = device if device is not None else learner.mac.agent.fc2.weight.device
    return {name: th.zeros_like(parameter, device=target)
            for name, parameter in learner.mac.agent.named_parameters()
            if parameter.requires_grad}
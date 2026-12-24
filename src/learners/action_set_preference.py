"""Recurrent action-set replay for a shared SMAC VDN agent."""
from time import perf_counter
from types import SimpleNamespace

import torch as th
from torch.nn.utils.rnn import pad_sequence

from components.episode_buffer import EpisodeBatch


def unroll(mac, batch, steps):
    previous_hidden = mac.hidden_states
    roster = {key: getattr(mac, key) for key in ("_hidden_agents", "current_agents") if hasattr(mac, key)}
    mac.init_hidden(batch.batch_size)
    try:
        return th.stack([mac.forward(batch, t=t) for t in range(steps)], dim=1)
    finally:
        mac.hidden_states = previous_hidden
        for key, value in roster.items():
            setattr(mac, key, value)


def decision_masks(batch):
    # The runner fills one final bootstrap observation even for a timeout.
    filled = batch["filled"].bool()
    terminal = batch["terminated"][:, :-1].bool()
    after_terminal = th.cat((th.zeros_like(terminal[:, :1]), terminal[:, :-1]), dim=1)
    decision = filled[:, :-1] & filled[:, 1:] & (after_terminal.cumsum(dim=1) == 0)
    legal = batch["avail_actions"][:, :-1].bool()
    # In SMACv2, a dead agent has only action 0 (no-op) available.
    alive = legal[..., 1:].any(dim=-1)
    return legal, decision & alive


def reference_gaps(batch, reference_q):
    legal, _ = decision_masks(batch)
    best = reference_q.masked_fill(~legal, -th.inf).amax(dim=-1, keepdim=True)
    return (best - reference_q).masked_fill(~legal, th.inf)


def good_mask_from_gaps(batch, gaps, delta):
    legal, decision = decision_masks(batch)
    good = legal & decision.unsqueeze(-1) & (gaps <= delta)
    # Keep the serialized time axis aligned with the full EpisodeBatch.
    final = th.zeros_like(batch["avail_actions"][:, -1:], dtype=th.bool)
    return th.cat((good, final), dim=1)


def make_good_mask(batch, reference_q, delta):
    gaps = reference_gaps(batch, reference_q)
    return good_mask_from_gaps(batch, gaps, delta), gaps


def set_counts(legal, decisions, good):
    sizes = good.sum(dim=-1)
    return th.stack((decisions.sum(), (sizes * decisions).sum(),
                     (decisions & (sizes == 1)).sum(),
                     (decisions & (sizes == legal.sum(dim=-1))).sum()))


def set_statistics(count, size, singleton, all_actions):
    return dict(decision_states=int(count),
                average_good_set_size=size / count if count else None,
                singleton_ratio=singleton / count if count else None,
                all_action_ratio=all_actions / count if count else None)


def preference_loss(mac, batch, good, margin):
    """ASPR-Max hinge objective for the legacy action-set method."""
    legal, decision = decision_masks(batch)
    good = good[:, :-1] & legal
    bad = legal & ~good
    valid = decision & good.any(dim=-1) & bad.any(dim=-1)
    q = unroll(mac, batch, batch.max_seq_length - 1)
    q_good = q.masked_fill(~good, -th.inf).amax(dim=-1).masked_fill(~valid, 0)
    q_bad = q.masked_fill(~bad, -th.inf).amax(dim=-1).masked_fill(~valid, 0)
    slack = q_bad - q_good + margin
    loss_sum = slack.relu().masked_fill(~valid, 0).sum()
    count = valid.sum()
    denominator = count.clamp_min(1)
    greedy = q.detach().masked_fill(~legal, -th.inf).argmax(dim=-1, keepdim=True)
    outside = valid & ~good.gather(-1, greedy).squeeze(-1)
    violations = (valid & (slack > 0)).sum()
    stats = th.stack((loss_sum.detach(), q_good.detach().sum(), q_bad.detach().sum(),
                      violations, outside.sum())) / denominator
    return loss_sum / denominator, count, th.cat((stats, count.reshape(1),
                                                   set_counts(legal, decision, good), violations.reshape(1)))


def preference_statistics(summary):
    loss, q_good, q_bad, violation, outside, count, *set_stats, nonzero = summary
    return dict(loss=loss if count else None, q_good_max=q_good if count else None,
                q_bad_max=q_bad if count else None, violation_ratio=violation if count else None,
                greedy_outside_ratio=outside if count else None,
                valid_states=int(count), nonzero_loss_states=int(nonzero), **set_statistics(*set_stats))


def pack_episode(batch, length, **metadata):
    from drivers.continual.memory.episodes import pack_episode as pack
    return pack(batch, length, **metadata)


def _shape_tuple(value):
    return tuple(value) if isinstance(value, (tuple, list)) else (value,)


def historical_groups(scheme, groups, pool):
    """Agent count recorded by the historical task, when the pool carries one.

    A continual sequence may change the real agent count per task while one
    experiment group keeps a fixed observation/action width. Each stored pool
    records its own ``layout``; that count is used to rebuild the batch instead
    of the current task's count.
    """
    layout = (pool or {}).get("layout") or {}
    count = layout.get("n_agents")
    if count is None:
        return groups
    count = int(count)
    if count == groups["agents"]:
        return groups
    obs_shape = layout.get("obs_shape")
    if obs_shape is not None and _shape_tuple(obs_shape) != _shape_tuple(scheme["obs"]["vshape"]):
        raise ValueError(f"historical pool observation width {obs_shape} does not match the shared scheme")
    n_actions = layout.get("n_actions")
    if n_actions is not None and int(n_actions) != scheme["avail_actions"]["vshape"][0]:
        raise ValueError(f"historical pool action width {n_actions} does not match the shared scheme")
    return dict(groups, agents=count)


def batch_episodes(episodes, scheme, groups, device, *, pool=None, include_good=True, include_old_q=False):
    layout = (pool or {}).get("layout") or {}
    if layout.get("architecture") in ("pia", "pin"):
        # The first task's scheme is only a template. Never resize or reorder old Qs.
        scheme = dict(scheme)
        for field in ("obs", "actions_onehot", "avail_actions"):
            width = layout["obs_shape" if field == "obs" else "n_actions"]
            scheme[field] = dict(scheme[field], vshape=(width,))
    groups = historical_groups(scheme, groups, pool)
    fields = ("obs", "actions_onehot", "avail_actions", "terminated", "filled")
    batch_scheme = {key: scheme[key] for key in fields}
    if include_old_q:
        fields += ("old_q_values",)
        batch_scheme["old_q_values"] = dict(scheme["avail_actions"], dtype=th.float32)
    data = {key: pad_sequence([ep["data"][key] for ep in episodes], batch_first=True).to(device)
            for key in fields}
    steps = data["obs"].shape[1]
    batch = EpisodeBatch(batch_scheme, groups, len(episodes), steps,
                         data=SimpleNamespace(transition_data=data, episode_data={}), device=device)
    good = None
    if include_good:
        good = pad_sequence([ep["good_mask"] for ep in episodes], batch_first=True).to(device)
    return batch, good


class ActionSetPreference:
    statistics = staticmethod(preference_statistics)

    def __init__(self, settings, rng, scheme, groups, log):
        self.settings = settings
        self.rng = rng
        self.scheme = scheme
        self.groups = groups
        self.log = log
        from drivers.continual.memory import PreferenceHistory

        self.history = PreferenceHistory()
        self.phase = None
        self.task = None
        self.report = None
        self.forward_events = None
        self.recorded_updates = 0
        self.participating_updates = 0

    def begin_update(self):
        self.update_started = perf_counter()

    def sample(self):
        if "batch_episodes_per_task" in self.settings:
            return self.history.sample_per_task(self.task, self.settings["batch_episodes_per_task"], self.rng)
        return self.history.sample(self.task, self.settings["batch_episodes"], self.rng)

    def task_loss(self, mac, pool, episodes):
        batch, good = batch_episodes(episodes, self.scheme, self.groups, mac.args.device, pool=pool)
        return preference_loss(mac, batch, good, self.settings["margin"])

    @staticmethod
    def reduce_task_losses(losses, counts):
        included = counts > 0
        return (th.stack(losses) * included).sum() / included.sum().clamp_min(1)

    def __call__(self, mac):
        start = perf_counter()
        rows, summaries, losses, valid_counts = [], [], [], []
        sampled = self.sample()
        events = None
        if sampled and th.device(mac.args.device).type == "cuda":
            if self.forward_events is None:
                self.forward_events = tuple(th.cuda.Event(enable_timing=True) for _ in range(2))
            events = self.forward_events
            events[0].record()
        for pool, episode_ids in sampled:
            episodes = [pool["episodes"][i] for i in episode_ids]
            loss, count, summary = self.task_loss(mac, pool, episodes)
            rows.append(dict(task=pool["task"], source_phase=pool["phase"],
                             pool_size=len(pool["episodes"]), episode_ids=episode_ids,
                             sampled_episodes=len(episode_ids)))
            if hasattr(self, "sample_diagnostics"):
                rows[-1].update(self.sample_diagnostics(episodes))
            summaries.append(summary)
            losses.append(loss)
            valid_counts.append(count)
        result = None
        counts = None
        if losses:
            counts = th.stack(valid_counts)
            result = self.reduce_task_losses(losses, counts)
        if events is not None:
            events[1].record()
        self.report = (rows, summaries, counts, perf_counter() - start, events)
        return result

    def record(self, td_loss, total_loss, pref_loss, t_env):
        rows, summaries, counts, elapsed, events = self.report
        header = th.stack((td_loss.detach(), total_loss.detach(),
                           td_loss.new_zeros(()) if pref_loss is None else pref_loss.detach()))
        counts = counts if counts is not None else header.new_empty(0)
        values = th.cat((header, counts, *summaries)).cpu().tolist()
        update_seconds = perf_counter() - self.update_started
        forward_cuda_seconds = events[0].elapsed_time(events[1]) / 1000 if events else None
        offset = len(header) + len(rows)
        for row, summary in zip(rows, summaries):
            end = offset + summary.numel()
            row.update(self.statistics(values[offset:end]))
            offset = end
        constrained = int(sum(values[len(header):len(header) + len(rows)]))
        participated = constrained > 0 and self.settings["weight"] != 0
        self.recorded_updates += 1
        self.participating_updates += int(participated)
        self.log(dict(phase=self.phase, task=self.task, t_env=t_env, td_loss=values[0],
                      total_loss=values[1], preference_loss=values[2],
                      preference_loss_nonzero=values[2] != 0, historical_tasks=rows,
                      historical_episode_count=sum(row["sampled_episodes"] for row in rows),
                      decision_states=sum(row["decision_states"] for row in rows),
                      constrained_states=constrained,
                      valid_pairs=sum(row.get("valid_pairs", 0) for row in rows)
                      if all("valid_pairs" in row for row in rows) else None,
                      nonzero_loss_states=sum(row["nonzero_loss_states"] for row in rows),
                      preference_participated_update=participated,
                      preference_recorded_updates=self.recorded_updates,
                      preference_participating_updates=self.participating_updates,
                      preference_participation_rate=self.participating_updates / self.recorded_updates,
                      preference_prepare_seconds=elapsed, preference_forward_cuda_seconds=forward_cuda_seconds,
                      learner_update_seconds=update_seconds))
        self.report = None

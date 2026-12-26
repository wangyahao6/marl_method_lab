"""Greedy Action Consolidation on recurrent, decentralized VDN decisions."""

from collections import Counter, defaultdict

import numpy as np
import torch as th

from learners.action_set_preference import ActionSetPreference, batch_episodes, decision_masks, unroll


CONTEXT_FIELDS = ("obs", "actions_onehot", "avail_actions", "terminated", "filled")


def action_gap(q, legal, action):
    """Signed advantage of a specified action over every other legal action."""
    others = legal.scatter(-1, action.unsqueeze(-1), False)
    opponent = q.masked_fill(~others, -th.inf).max(dim=-1).values
    chosen = q.gather(-1, action.unsqueeze(-1)).squeeze(-1)
    return chosen - opponent


def aligned_reference(online, target, legal):
    online_action = online.masked_fill(~legal, -th.inf).argmax(dim=-1)
    target_action = target.masked_fill(~legal, -th.inf).argmax(dim=-1)
    gap = th.minimum(action_gap(online, legal, online_action),
                     action_gap(target, legal, target_action))
    return online_action, gap, online_action == target_action


class GreedyActionConsolidation(ActionSetPreference):
    def __init__(self, settings, rng, scheme, groups, log):
        super().__init__(settings, rng, scheme, groups, log)
        self.slots = []
        self.candidates_seen = 0
        self.sampling_index = []

    def _assign_slots(self, candidates):
        """Algorithm 1: retain the last assignment per slot before labeling."""
        assigned = {}
        capacity = self.settings["capacity"]
        for chunk in candidates:
            filling = min(capacity - len(self.slots), len(chunk))
            for record in chunk[:filling]:
                assigned[len(self.slots)] = record
                self.slots.append(None)
            count = len(chunk)
            lifetime = self.candidates_seen + np.arange(filling + 1, count + 1, dtype=np.int64)
            draws = self.rng.integers(lifetime)
            for i in np.flatnonzero(draws < capacity):
                assigned[int(draws[i])] = chunk[filling + i]
            self.candidates_seen += count
        return assigned

    @th.no_grad()
    def consolidate(self, online, target, replay, phase, task, chunk_size=32):
        """Algorithms 3 and 4: apply online/target alignment only to assigned candidates."""
        context = replay[CONTEXT_FIELDS]

        def candidates():
            for start in range(0, replay.episodes_in_buffer, chunk_size):
                batch = context[start:min(start + chunk_size, replay.episodes_in_buffer)]
                legal, decisions = decision_masks(batch)
                coordinates = (decisions & (legal.sum(dim=-1) >= 2)).nonzero().cpu().numpy()
                coordinates[:, 0] += start
                yield coordinates

        before = self.candidates_seen
        assigned = self._assign_slots(candidates())
        by_episode = defaultdict(list)
        for slot, (episode, step, agent) in assigned.items():
            by_episode[int(episode)].append((slot, int(step), int(agent)))

        accepted = 0
        episode_ids = list(by_episode)
        for start in range(0, len(episode_ids), chunk_size):
            indices = episode_ids[start:start + chunk_size]
            coordinates = [(row, slot, step, agent) for row, episode in enumerate(indices)
                           for slot, step, agent in by_episode[episode]]
            steps = max(step for _, _, step, _ in coordinates) + 1
            batch = context[indices, :steps + 1]
            batch.to(online.args.device)
            legal, _ = decision_masks(batch)
            row, _, step, agent = zip(*coordinates)
            lookup = (row, step, agent)
            online_q = unroll(online, batch, steps)[lookup]
            target_q = unroll(target, batch, steps)[lookup]
            actions, gaps, matches = aligned_reference(online_q, target_q, legal[lookup])
            episodes = {}
            for i, (action, gap, match) in enumerate(zip(actions.tolist(), gaps.tolist(), matches.tolist())):
                if match:
                    source, index, t, actor = coordinates[i]
                    if source not in episodes:
                        length = max(entry[1] for entry in by_episode[indices[source]]) + 2
                        episodes[source] = dict(data={key: batch[key][source, :length].detach().cpu().clone()
                                                      for key in CONTEXT_FIELDS})
                    self.slots[index] = (phase, task, episodes[source], t, actor, action, gap)
                    accepted += 1

        self.reindex()
        records_by_task = Counter(record[1] for record in self.slots if record is not None)
        return dict(phase=phase, task=task, candidates=self.candidates_seen - before,
                    lifetime_candidates=self.candidates_seen, assigned=len(assigned), aligned=accepted,
                    occupied=len(self.sampling_index), slots=len(self.slots),
                    records_by_task=dict(records_by_task))

    def reindex(self):
        pools = {}
        self.sampling_index = []
        for record in self.slots:
            if record is None:
                continue
            source_phase, source_task, *_ = record
            pool = pools.setdefault(source_phase, dict(task=source_task, phase=source_phase, episodes=[]))
            self.sampling_index.append((pool, len(pool["episodes"])))
            pool["episodes"].append(record)
    def snapshot(self):
        return dict(slots=self.slots, candidates_seen=self.candidates_seen, rng=self.rng.bit_generator.state)

    def sample(self):
        count = min(len(self.sampling_index), self.settings["batch_size"])
        groups = {}
        for index in self.rng.choice(len(self.sampling_index), size=count, replace=False):
            pool, local_index = self.sampling_index[index]
            groups.setdefault(pool["phase"], (pool, []))[1].append(local_index)
        return list(groups.values())

    def task_loss(self, mac, pool, records):
        contexts = {}
        lookup = []
        actions, gaps = [], []
        for _, _, episode, step, agent, action, gap in records:
            row = contexts.setdefault(id(episode), (len(contexts), episode))[0]
            lookup.append((row, step, agent))
            actions.append(action)
            gaps.append(gap)
        batch, _ = batch_episodes([ep for _, ep in contexts.values()], self.scheme, self.groups,
                                  mac.args.device, include_good=False)
        row, step, agent = zip(*lookup)
        index = (row, step, agent)
        q = unroll(mac, batch, max(step) + 1)[index]
        legal = batch["avail_actions"][index].bool()
        actions = th.tensor(actions, dtype=th.long, device=q.device)
        historical = q.new_tensor(gaps)
        current = action_gap(q, legal, actions)
        penalties = (self.settings["rho"] * historical - current).relu()
        loss = penalties.mean()
        with th.no_grad():
            flips = (q.masked_fill(~legal, -th.inf).argmax(dim=-1) != actions).sum()
            count = flips.new_tensor(len(records))
            summary = th.stack((loss.detach(), count, (penalties > 0).sum(), flips,
                                historical.mean(), current.mean()))
        return loss, count, summary

    @staticmethod
    def statistics(summary):
        loss, count, active, flips, historical, current = summary
        return dict(loss=loss, decision_states=int(count), valid_states=int(count), valid_pairs=int(count),
                    nonzero_loss_states=int(active), margin_violation_rate=active / count,
                    top1_flip_rate=flips / count, historical_gap_mean=historical, current_gap_mean=current)

    @staticmethod
    def sample_diagnostics(records):
        return dict(sampled_records=len(records), sampled_episodes=len({id(record[2]) for record in records}))

    @staticmethod
    def reduce_task_losses(losses, counts):
        return (th.stack(losses) * counts).sum() / counts.sum()

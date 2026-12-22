"""Task-aware episodic replay for continual VDN baselines."""
from collections import deque

import numpy as np

from components.episode_buffer import ReplayBuffer


def balanced_sample_counts(task, historical, batch_size):
    count = batch_size // 2 if historical else batch_size
    counts = {task: count}
    if historical:
        share, extra = divmod(batch_size - count, len(historical))
        for index, owner in enumerate(np.random.permutation(historical).tolist()):
            quota = share + (index < extra)
            if quota:
                counts[owner] = quota
    return counts


def sample_episode_indices(available, count):
    """Use unique episodes first and fill a small task's quota with replacement."""
    unique = min(count, available)
    indices = (list(range(unique)) if count == available else
               np.random.choice(available, unique, replace=False).tolist())
    if count > unique:
        indices += np.random.choice(available, count - unique).tolist()
    return indices


class TaskReplayBuffer(ReplayBuffer):
    """Use the existing tensor storage with task-specific slot ownership."""

    def __init__(self, scheme, groups, buffer_size, max_seq_length, preprocess, mode, order,
                 history_episodes_per_task=None):
        super().__init__(scheme, groups, buffer_size, max_seq_length, preprocess=preprocess)
        self.mode = mode
        self.order = tuple(dict.fromkeys(order))
        self.history_episodes_per_task = history_episodes_per_task
        self.task = None
        self.slots = {}
        self.free_slots = deque(range(buffer_size)) if mode == 'er' else None
        self.last_sample_counts = {}

    def start_task(self, task):
        self.last_sample_counts = {}
        if task == self.task:
            return
        self.task = task
        if self.mode == 'ft':
            self.buffer_index = 0
            self.episodes_in_buffer = 0
            return
        self.slots.setdefault(task, deque())
        for owner, quota in self._quotas().items():
            slots = self.slots[owner]
            while len(slots) > quota:
                self.free_slots.append(slots.popleft())
                self.episodes_in_buffer -= 1

    def _quotas(self):
        owners = [task for task in self.order if task == self.task or self.slots.get(task)]
        if self.history_episodes_per_task is not None:
            historical = [task for task in owners if task != self.task]
            quotas = {task: self.history_episodes_per_task for task in historical}
            quotas[self.task] = self.buffer_size - self.history_episodes_per_task * len(historical)
            return quotas
        base, extra = divmod(self.buffer_size, len(owners))
        return {task: base + (index < extra) for index, task in enumerate(owners)}

    def counts(self):
        if self.mode == 'ft':
            return {self.task: self.episodes_in_buffer}
        return {task: len(slots) for task, slots in self.slots.items()}

    def insert_episode_batch(self, batch):
        if self.mode == 'ft' and batch.max_seq_length == self.max_seq_length:
            super().insert_episode_batch(batch)
            return
        if self.mode == 'er':
            slots = self.slots[self.task]
            quota = self._quotas()[self.task]
        for row in range(batch.batch_size):
            if self.mode == 'ft':
                slot = self.buffer_index
                self.buffer_index = (slot + 1) % self.buffer_size
                self.episodes_in_buffer = min(self.buffer_size, self.episodes_in_buffer + 1)
            else:
                if len(slots) == quota:
                    slot = slots.popleft()
                else:
                    slot = self.free_slots.popleft()
                    self.episodes_in_buffer += 1
                slots.append(slot)
            length = batch.max_seq_length
            for key, target in self.data.transition_data.items():
                target[slot, :length].copy_(batch[key][row])
                target[slot, length:].zero_()
            for key, target in self.data.episode_data.items():
                target[slot].copy_(batch[key][row])

    def _historical(self):
        return [task for task, slots in self.slots.items() if task != self.task and slots]

    def can_sample(self, batch_size):
        if self.mode == 'ft':
            return super().can_sample(batch_size)
        required = batch_size // 2 if self._historical() else batch_size
        return len(self.slots[self.task]) >= required

    def sample(self, batch_size):
        if self.mode == 'ft':
            batch = super().sample(batch_size)
            self.last_sample_counts = {self.task: batch_size}
            return batch
        if not self.can_sample(batch_size):
            raise ValueError('Not enough current-task episodes to sample a replay batch')
        counts = balanced_sample_counts(self.task, self._historical(), batch_size)
        indices = []
        for task, count in counts.items():
            slots = self.slots[task]
            indices.extend(slots[index] for index in sample_episode_indices(len(slots), count))
        self.last_sample_counts = counts
        return self[indices]


def make_replay_buffer(args, order, scheme, groups, max_seq_length, preprocess):
    mode = getattr(args, 'replay_on_switch', 'retain')
    history_cap = getattr(args, 'er_history_episodes_per_task', None)
    if history_cap is not None:
        if mode != 'er':
            raise ValueError('er_history_episodes_per_task requires replay_on_switch=er')
        if type(history_cap) is not int or history_cap <= 0:
            raise ValueError('er_history_episodes_per_task must be a positive integer')
    if mode == 'retain':
        return ReplayBuffer(scheme, groups, args.buffer_size, max_seq_length, preprocess=preprocess)
    if mode not in ('ft', 'er'):
        raise ValueError('replay_on_switch must be retain, ft or er')
    if args.buffer_size < args.batch_size:
        raise ValueError('Replay capacity must hold a full batch')
    if mode == 'er':
        tasks = len(set(order))
        if args.batch_size < 2 or args.batch_size % 2:
            raise ValueError('VDN-ER needs an even batch size and room for each task to supply half a batch')
        if history_cap is not None:
            current_room = args.buffer_size - history_cap * max(tasks - 1, 0)
            if current_room < args.batch_size // 2:
                raise ValueError(
                    'ER with er_history_episodes_per_task needs room in buffer_size for all historical '
                    'task caps plus half a batch for the current task'
                )
        elif args.buffer_size // tasks < args.batch_size // 2:
            raise ValueError('VDN-ER needs an even batch size and room for each task to supply half a batch')
    return TaskReplayBuffer(scheme, groups, args.buffer_size, max_seq_length, preprocess, mode, order,
                            history_episodes_per_task=history_cap)


def restore_replay_buffer(buffer, saved, previous_tasks):
    """Recover task ownership from new snapshots or a known single-task legacy prefix."""
    if isinstance(saved, TaskReplayBuffer):
        if not isinstance(buffer, TaskReplayBuffer) or saved.mode != buffer.mode:
            raise ValueError('Use the same replay mode as the parent snapshot')
        if saved.buffer_size != buffer.buffer_size:
            raise ValueError('Use the same replay capacity as the parent snapshot')
        if getattr(saved, 'history_episodes_per_task', None) != buffer.history_episodes_per_task:
            raise ValueError('Use the same ER historical episode cap as the parent snapshot')
        if saved.scheme != buffer.scheme or saved.max_seq_length != buffer.max_seq_length:
            raise ValueError('Parent replay schema differs from the current environment')
        if saved.mode == 'er' and not set(saved.slots).issubset(buffer.order):
            raise ValueError('Parent replay contains tasks missing from the current sequence')
        saved.order = buffer.order
        saved.history_episodes_per_task = buffer.history_episodes_per_task
        return saved
    if not isinstance(buffer, TaskReplayBuffer):
        return saved
    tasks = set(previous_tasks)
    if len(tasks) != 1:
        if buffer.mode == 'er':
            raise ValueError('VDN-ER needs task-tagged replay or a known single-task parent')
        return buffer
    if saved.buffer_size != buffer.buffer_size:
        raise ValueError('Use the same replay capacity as the parent snapshot')
    if saved.scheme != buffer.scheme or saved.max_seq_length != buffer.max_seq_length:
        raise ValueError('Parent replay schema differs from the current environment')
    task, = tasks
    buffer.start_task(task)
    buffer.data = saved.data
    buffer.episodes_in_buffer = saved.episodes_in_buffer
    buffer.buffer_index = saved.buffer_index
    if buffer.mode == 'er':
        count = saved.episodes_in_buffer
        indices = range(count)
        if count == saved.buffer_size:
            indices = (*range(saved.buffer_index, count), *range(saved.buffer_index))
        buffer.slots[task].extend(indices)
        buffer.free_slots = deque(range(count, buffer.buffer_size))
    return buffer


def start_replay_task(buffer, task):
    if isinstance(buffer, TaskReplayBuffer):
        buffer.start_task(task)
        state = {'replay_mode': buffer.mode, 'replay_task_episodes': buffer.counts()}
        if getattr(buffer, 'history_episodes_per_task', None) is not None:
            state['replay_history_episodes_per_task'] = buffer.history_episodes_per_task
        return state
    return {}


def log_first_replay_batch(buffer, append, out, phase, task, t_env):
    append(out / 'replay_samples.jsonl', dict(
        phase=phase, task=task, t_env=t_env, mode=buffer.mode,
        sampled_task_episodes=buffer.last_sample_counts))

"""Task-balanced replay for VDN and QMIX tasks with different episode layouts."""

from a2_local_gem import td_loss_terms
from components.task_replay import balanced_sample_counts, sample_episode_indices
from modules.mixers.qmix import is_qmix_mixer


class SMACSequenceReplay:
    def __init__(self, capacity, history_episodes_per_task=None):
        if history_episodes_per_task is not None and (
                type(history_episodes_per_task) is not int or history_episodes_per_task <= 0):
            raise ValueError("history_episodes_per_task must be a positive integer")
        self.capacity = capacity
        self.history_episodes_per_task = history_episodes_per_task
        self.history = {}
        self.current_capacity = capacity

    def start(self, task=None):
        if task is not None:
            self.history.pop(task, None)
        if self.history_episodes_per_task is not None:
            quota = self.history_episodes_per_task
            for owner, episodes in list(self.history.items()):
                if episodes.batch_size > quota:
                    self.history[owner] = episodes[list(range(episodes.batch_size - quota,
                                                              episodes.batch_size))]
            self.current_capacity = self.capacity
            return
        share, extra = divmod(self.capacity, len(self.history) + 1)
        for index, owner in enumerate(self.history):
            episodes = self.history[owner]
            quota = share + (index < extra)
            if episodes.batch_size > quota:
                self.history[owner] = episodes[list(range(episodes.batch_size - quota,
                                                          episodes.batch_size))]
        self.current_capacity = share

    def finish(self, task, buffer):
        count = buffer.episodes_in_buffer
        if count:
            start = buffer.buffer_index if count == buffer.buffer_size else 0
            indices = list(range(start, count)) + list(range(start))
            if self.history_episodes_per_task is not None:
                quota = min(count, self.history_episodes_per_task)
            else:
                share, extra = divmod(self.capacity, len(self.history) + 2)
                quota = share + (len(self.history) < extra)
            self.history[task] = buffer[indices[-quota:]]

    def counts(self):
        return {owner: episodes.batch_size for owner, episodes in self.history.items()}

    def current_count(self, batch_size):
        return batch_size // 2 if self.history else batch_size

    def reference_terms(self, learner, task, batch_size):
        if not self.history:
            return None, {task: batch_size}
        counts = balanced_sample_counts(task, list(self.history), batch_size)
        error_sum = count = 0
        for owner, episodes in self.history.items():
            if owner not in counts:
                continue
            indices = sample_episode_indices(episodes.batch_size, counts[owner])
            batch = episodes[indices]
            batch = batch[:, :int(batch.max_t_filled())]
            batch.to(learner.args.device)
            mixers = None
            if is_qmix_mixer(getattr(learner.args, "mixer", None)):
                mixers = (learner.mixer, learner.target_mixer)
            error, transitions = td_loss_terms(learner.mac, learner.target_mac, batch, learner.args,
                                               mixers=mixers)
            error_sum = error_sum + error
            count = count + transitions
        return (error_sum, count), counts

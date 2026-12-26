"""Use the historical recurrent GAC loss with the source task's own layout."""
from learners.gac import GreedyActionConsolidation
from .base import ContinualMethod


class GAC(ContinualMethod):
    name = "gac"

    def __init__(self, config, args, **kwargs):
        super().__init__(config, args, **kwargs)
        self.memory = GreedyActionConsolidation(config, self.rng, self.scheme, self.groups, None)
        self.layouts = {}
        self.tasks_seen = 0

    def on_task_end(self, learner, task, phase, buffer, *, rng=None):
        self.layouts[phase] = buffer.scheme, buffer.groups
        self.tasks_seen += 1
        return self.memory.consolidate(learner.mac, learner.target_mac, buffer, phase, task)

    def regularization_loss(self, learner):
        total, count = 0, 0
        for pool, indices in self.memory.sample():
            self.memory.scheme, self.memory.groups = self.layouts[pool["phase"]]
            records = [pool["episodes"][i] for i in indices]
            loss, _, _ = self.memory.task_loss(learner.mac, pool, records)
            total += loss * len(records)
            count += len(records)
        if count:
            return self.config["weight"] * total / count

    def state_dict(self):
        return dict(self.memory.snapshot(), layouts=self.layouts, tasks_seen=self.tasks_seen)

    def load_state_dict(self, state):
        self.layouts = state["layouts"]
        self.tasks_seen = state["tasks_seen"]
        self.rng.bit_generator.state = state["rng"]
        self.memory.slots = state["slots"]
        self.memory.candidates_seen = state["candidates_seen"]
        self.memory.reindex()

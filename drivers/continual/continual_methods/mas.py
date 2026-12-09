"""MAS baseline for the shared recurrent VDN agent.

Reference: MEAL ``references/meal/upstream/experiments/continual/mas.py`` and
the VDN call site in ``references/meal/upstream/experiments/algos/vdn.py``.

MAS and Online EWC share the MEAL VDN Q-output sensitivity estimator and the
same penalty expression, but the state update differs from EWC:

* the new task's importance is first normalized by its mean absolute value
  (``normalize_task``, MEAL MAS default), which removes the raw scale of the
  current task before it enters history;
* the normalized importance is then integrated with the exponential moving
  average (or the configured ``multi``/``last`` rule).

This task-level normalization is the part that must not be copied from EWC.
The anchor is again the parameter snapshot at the end of the finished task and
the first task produces no regularization loss.
"""


from .reg_base import RegularizedMethod


class MAS(RegularizedMethod):
    name = "mas"

    def _normalize_task(self, importance):
        if not self.config["normalize_task"]:
            return {name: value.detach().clone() for name, value in importance.items()}, None
        total = sum(float(value.abs().sum().item()) for value in importance.values())
        count = sum(value.numel() for value in importance.values())
        mean_abs = total / (count + 1e-8)
        normalized = {name: value / (mean_abs + 1e-8) for name, value in importance.items()}
        return normalized, mean_abs

    def update_state(self, learner, importance, *, raw_statistics=None):
        parameters = dict(self.agent_parameters(learner))
        self._check_parameter_sets(parameters)
        normalized, normalization_scale = self._normalize_task(importance)
        previous = {name: self.importance.get(name) for name in normalized}
        if self.mode == "last":
            combined = {name: value.detach().clone() for name, value in normalized.items()}
        elif self.mode == "multi":
            combined = {name: value if previous[name] is None else previous[name] + value
                        for name, value in normalized.items()}
        else:  # MAS exponential moving average over normalized task importance
            combined = {name: (self.decay * previous[name] if previous[name] is not None else 0.0)
                        + (1.0 - self.decay) * value for name, value in normalized.items()}
        self.importance = combined
        self.anchor = {name: parameter.detach().clone()
                       for name, parameter in parameters.items()}
        self.tasks_seen += 1
        statistics = self._statistics(self.importance)
        return dict(tasks_seen=self.tasks_seen,
                    importance_mean_abs=statistics["mean_abs"],
                    importance_max_abs=statistics["max_abs"],
                    normalization_scale=normalization_scale,
                    normalize_task=bool(self.config["normalize_task"]),
                    anchor_parameters=len(self.anchor),
                    regularization_active=self.tasks_seen > 0)
"""Online EWC baseline for the shared recurrent VDN agent.

Reference: MEAL ``references/meal/upstream/experiments/continual/ewc.py`` and
the VDN call site in ``references/meal/upstream/experiments/algos/vdn.py``.

The importance estimator is the MEAL VDN Q-output sensitivity implemented in
``importance.py``; this is not a policy Fisher.  The update rule is Online EWC:
``F_t = decay * F_{t-1} + (1 - decay) * F_t^new`` and the anchor becomes the
parameters at the end of the finished task.  The first task creates the anchor
and importance state but never adds a regularization loss.
"""


from .reg_base import RegularizedMethod


class OnlineEWC(RegularizedMethod):
    name = "ewc"

    def update_state(self, learner, importance, *, raw_statistics=None):
        parameters = dict(self.agent_parameters(learner))
        self._check_parameter_sets(parameters)
        previous = {name: self.importance.get(name) for name in importance}
        if self.mode == "last":
            combined = {name: value.detach().clone() for name, value in importance.items()}
        elif self.mode == "multi":
            combined = {name: value if previous[name] is None else previous[name] + value
                        for name, value in importance.items()}
        else:  # Online EWC exponential average, including the zero initial state
            combined = {name: (self.decay * previous[name] if previous[name] is not None else 0.0)
                        + (1.0 - self.decay) * value for name, value in importance.items()}
        self.importance = combined
        self.anchor = {name: parameter.detach().clone()
                       for name, parameter in parameters.items()}
        self.tasks_seen += 1
        statistics = self._statistics(self.importance)
        return dict(tasks_seen=self.tasks_seen,
                    importance_mean_abs=statistics["mean_abs"],
                    importance_max_abs=statistics["max_abs"],
                    anchor_parameters=len(self.anchor),
                    regularization_active=self.tasks_seen > 0)
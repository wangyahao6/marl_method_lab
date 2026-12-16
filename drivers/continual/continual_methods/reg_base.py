"""Shared state and penalty for parameter-regularization baselines (EWC/MAS).

The two methods knowingly share the storage format and the penalty expression
(``0.5 * coef * sum(importance * (theta - anchor)**2) / n_params``, as in MEAL).
Their *state updates* are implemented separately: EWC follows the Online EWC
exponential average, MAS first normalizes the new task importance and then
applies its exponential average.
"""


from .base import ContinualMethod
from .episodes import pack_buffer_episodes
from .importance import q_output_sensitivity


class RegularizedMethod(ContinualMethod):
    def __init__(self, config, args, *, scheme=None, groups=None, seed=0):
        super().__init__(config, args, scheme=scheme, groups=groups, seed=seed)
        self.coef = float(config["coef"])
        self.mode = config["importance_mode"]
        self.decay = float(config["importance_decay"])
        self.anchor = {}
        self.importance = {}
        self.tasks_seen = 0
        self.last_regularization_loss = None
        self.last_task_summary = {}
        self.phase = None
        self.task = None

    # -- state validation --------------------------------------------------
    def _check_parameter_sets(self, parameters):
        """Strictly require anchor/importance keys and shapes to match the agent."""
        if not self.tasks_seen:
            return
        names = set(parameters)
        if set(self.anchor) != names:
            missing = sorted(names - set(self.anchor))
            extra = sorted(set(self.anchor) - names)
            raise ValueError(f"{self.name} anchor parameter names do not match the "
                             f"current agent (missing={missing}, extra={extra})")
        if set(self.importance) != names:
            missing = sorted(names - set(self.importance))
            extra = sorted(set(self.importance) - names)
            raise ValueError(f"{self.name} importance parameter names do not match the "
                             f"current agent (missing={missing}, extra={extra})")
        for name, parameter in parameters.items():
            if self.anchor[name].shape != parameter.shape:
                raise ValueError(f"{self.name} anchor shape for {name!r} does not match "
                                 f"the current agent: {tuple(self.anchor[name].shape)} vs "
                                 f"{tuple(parameter.shape)}")
            if self.importance[name].shape != parameter.shape:
                raise ValueError(f"{self.name} importance shape for {name!r} does not "
                                 f"match the current agent: "
                                 f"{tuple(self.importance[name].shape)} vs "
                                 f"{tuple(parameter.shape)}")

    def _validate_state(self, learner):
        self._check_parameter_sets(dict(self.agent_parameters(learner)))

    # -- penalty -----------------------------------------------------------
    def regularization_loss(self, learner):
        if self.tasks_seen == 0:
            return None
        if not self.anchor or not self.importance:
            raise ValueError(f"{self.name} state has tasks_seen={self.tasks_seen} but "
                             "is missing its anchor or importance")
        self._validate_state(learner)
        total = None
        count = 0
        for name, parameter in self.agent_parameters(learner):
            if name not in self.anchor or name not in self.importance:
                raise ValueError(f"continual method state is missing parameter {name!r}")
            difference = parameter - self.anchor[name]
            term = (self.importance[name] * difference * difference).sum()
            total = term if total is None else total + term
            count += parameter.numel()
        loss = 0.5 * self.coef * total / count
        self.last_regularization_loss = float(loss.detach().item())
        return loss

    def diagnostics(self, learner):
        stats = {"cl_tasks_seen": self.tasks_seen, "cl_weight": self.coef}
        if self.phase is not None:
            stats["cl_phase"] = self.phase
        if self.task is not None:
            stats["cl_task"] = self.task
        if self.anchor:
            statistics = self._statistics(self.importance)
            stats["cl_anchor_offset"] = self.anchor_offset(learner)
            if statistics["mean_abs"] is not None:
                stats["cl_importance_mean_abs"] = statistics["mean_abs"]
                stats["cl_importance_max_abs"] = statistics["max_abs"]
        return stats

    def anchor_offset(self, learner):
        if not self.anchor:
            return None
        total = 0.0
        for name, parameter in self.agent_parameters(learner):
            if name not in self.anchor:
                raise ValueError(f"continual method state is missing parameter {name!r}")
            total += float((parameter.detach() - self.anchor[name]).pow(2).sum().item())
        return total ** 0.5

    # -- task boundary -----------------------------------------------------
    def on_task_start(self, learner, task, phase):
        self.phase, self.task = phase, task
        return dict(method=self.name, task=task, phase=phase,
                    tasks_seen=self.tasks_seen, coef=self.coef)

    def on_task_end(self, learner, task, phase, buffer, *, rng=None):
        rng = rng if rng is not None else self._rng(phase)
        episodes = pack_buffer_episodes(buffer, self.config["importance_episodes"], rng)
        if not episodes:
            raise ValueError(f"{self.name} found no complete episodes for importance estimation")
        importance = q_output_sensitivity(
            learner, episodes, buffer.scheme, buffer.groups, device=self.device,
            episodes_limit=self.config["importance_episodes"],
            steps_limit=self.config["importance_steps"],
            stride=self.config["importance_stride"],
            normalize=self.config["normalize_importance"])
        if not importance:
            raise ValueError(f"{self.name} produced an empty importance estimate")
        offset_before = self.anchor_offset(learner)
        raw_statistics = self._statistics(importance)
        update = self.update_state(learner, importance, raw_statistics=raw_statistics)
        self.last_task_summary = dict(
            method=self.name, task=task, phase=phase, episodes=len(episodes),
            importance_episodes=self.config["importance_episodes"],
            importance_steps=self.config["importance_steps"],
            importance_stride=self.config["importance_stride"],
            normalize_importance=self.config["normalize_importance"],
            coef=self.coef, importance_mode=self.mode,
            importance_decay=self.decay,
            anchor_offset_before=offset_before,
            raw_importance_mean_abs=raw_statistics["mean_abs"],
            raw_importance_max_abs=raw_statistics["max_abs"],
            **{key: value for key, value in update.items()})
        return dict(self.last_task_summary)

    def update_state(self, learner, importance, *, raw_statistics=None):
        raise NotImplementedError

    # -- persistence -------------------------------------------------------
    def state_dict(self):
        return dict(name=self.name, version=1, config=dict(self.config),
                    tasks_seen=self.tasks_seen,
                    anchor=self._state_tensors(self.anchor),
                    importance=self._state_tensors(self.importance))

    def load_state_dict(self, state):
        if not isinstance(state, dict) or state.get("name") != self.name:
            raise ValueError(f"checkpoint does not contain a {self.name} continual state")
        if state.get("version") != 1:
            raise ValueError(f"unsupported {self.name} continual state version")
        if state.get("config") != self.config:
            raise ValueError(f"{self.name} state was produced with different settings; "
                             "the run must keep the same continual_method protocol")
        self.tasks_seen = int(state["tasks_seen"])
        self.anchor = self._restore_tensors(state.get("anchor", {}))
        self.importance = self._restore_tensors(state.get("importance", {}))
        if self.tasks_seen and set(self.anchor) != set(self.importance):
            raise ValueError(f"incomplete {self.name} continual state")
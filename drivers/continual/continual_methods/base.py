"""Common interface for the continual-learning baselines.

The trainer owns the method object (``learner.continual_method``) and calls:

* ``regularization_loss(learner)`` before backpropagation (EWC/MAS);
* ``after_backward(learner)`` after the TD gradient exists and before the
  optimizer step (A-GEM gradient projection);
* ``on_task_end(...)`` when a stage finishes, to update importance/anchor or
  store that stage's episode memory;
* ``state_dict()`` / ``load_state_dict()`` around model checkpoints.

Methods are deliberately independent from the action-preference objects; a
run selects either a ``continual_method`` or a preference ``method``.
"""
from math import isfinite

import numpy as np


class ContinualMethod:
    name = None

    def __init__(self, config, args, *, scheme=None, groups=None, seed=0):
        self.config = dict(config)
        self.device = args.device
        self.scheme = scheme
        self.groups = groups
        self.seed = int(seed)
        self.latest_update_stats = {}
        self.rng = np.random.default_rng((int(seed) + 700001) % (2 ** 32))

    # -- task boundary -----------------------------------------------------
    def on_task_start(self, learner, task, phase, **kwargs):
        return {}

    def on_episode_end(self, learner, episode_batch, t_env, *, task=None, phase=None):
        return {}

    def on_task_end(self, learner, task, phase, buffer, *, rng=None):
        return {}

    # -- training hooks ----------------------------------------------------
    def regularization_loss(self, learner):
        return None

    def after_backward(self, learner):
        return {}

    def diagnostics(self, learner):
        return {}

    # -- persistence -------------------------------------------------------
    def state_dict(self):
        raise NotImplementedError

    def load_state_dict(self, state):
        raise NotImplementedError

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def agent_parameters(learner):
        return [(name, parameter) for name, parameter in learner.mac.agent.named_parameters()
                if parameter.requires_grad]

    def _rng(self, salt=0):
        """Deterministic per-method RNG stream, independent of training RNG."""
        return np.random.default_rng((self.seed + 700001 + int(salt)) % (2 ** 32))

    def _state_tensors(self, mapping):
        return {name: value.detach().cpu().clone() for name, value in mapping.items()}

    def _restore_tensors(self, mapping):
        return {name: value.detach().to(self.device).clone() for name, value in mapping.items()}

    @staticmethod
    def _statistics(importance):
        if not importance:
            return dict(mean_abs=None, max_abs=None, l2=None, parameters=0)
        total = sum(float(value.abs().sum().item()) for value in importance.values())
        count = sum(value.numel() for value in importance.values())
        largest = max(float(value.abs().max().item()) for value in importance.values())
        l2 = sum(float(value.pow(2).sum().item()) for value in importance.values()) ** 0.5
        return dict(mean_abs=total / count if count else None, max_abs=largest,
                    l2=l2, parameters=count)


def scalar_diagnostics(values):
    """Keep only finite scalar values for metric rows."""
    result = {}
    for name, value in values.items():
        if isinstance(value, bool):
            result[name] = float(value)
        elif isinstance(value, (int, float)) and isfinite(float(value)):
            result[name] = float(value)
    return result
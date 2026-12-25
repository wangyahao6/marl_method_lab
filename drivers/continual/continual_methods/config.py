"""Pure validation for the independent ``continual_method`` protocol field.

The field is deliberately separate from ``method`` (the action-preference
families such as IGAPR/TKPR/CPR) so a continual-learning baseline and a
preference method cannot be enabled in the same run by accident.  It only
contains the settings needed by the three baselines added here.
"""
from math import isfinite

NAMES = ("ewc", "mas", "agem")
IMPORTANCE_MODES = ("online", "last", "multi")

# MEAL VDN defaults that are transferable to this repository:
# importance_mode=online, importance_decay=0.9, importance_episodes=5,
# importance_steps=101, importance_stride=5, normalize_importance=False.
# `coef` is NOT the MEAL value (its recorded config used 1e11 for its own
# Adam/JAX scale); it is a configurable starting value for this repository.
IMPORTANCE_DEFAULTS = dict(
    importance_mode="online",
    importance_decay=0.9,
    importance_episodes=5,
    importance_steps=101,
    importance_stride=5,
    normalize_importance=False,
)

DEFAULTS = {
    "ewc": dict({"name": "ewc", "coef": 10000.0}, **IMPORTANCE_DEFAULTS),
    "mas": dict({"name": "mas", "coef": 10000.0, "normalize_task": True},
                **IMPORTANCE_DEFAULTS),
    "agem": dict({"name": "agem", "memory_episodes_per_task": 100,
                  "sample_episodes_per_task": 8}),
}


def _number(value, name, *, minimum=0.0, upper=None, positive=False):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"continual_method.{name} must be a finite number")
    if positive and value <= minimum:
        raise ValueError(f"continual_method.{name} must be greater than {minimum}")
    if not positive and value < minimum:
        raise ValueError(f"continual_method.{name} must be at least {minimum}")
    if upper is not None and value >= upper:
        raise ValueError(f"continual_method.{name} must be less than {upper}")


def _integer(value, name, *, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"continual_method.{name} must be an integer >= {minimum}")


def _boolean(value, name):
    if type(value) is not bool:
        raise ValueError(f"continual_method.{name} must be a boolean")


def validate_continual_method(config):
    """Return the effective method settings, or raise for an invalid field."""
    if not isinstance(config, dict):
        raise ValueError("continual_method must be a JSON object")
    name = config.get("name")
    if name not in NAMES:
        raise ValueError(f"continual_method.name must be one of {NAMES}")
    defaults = DEFAULTS[name]
    unknown = set(config) - set(defaults)
    if unknown:
        raise ValueError(f"continual_method has unsupported keys for {name}: {sorted(unknown)}")
    effective = {**defaults, **config}
    if name == "agem":
        _integer(effective["memory_episodes_per_task"], "memory_episodes_per_task")
        _integer(effective["sample_episodes_per_task"], "sample_episodes_per_task")
        if effective["sample_episodes_per_task"] > effective["memory_episodes_per_task"]:
            raise ValueError("continual_method.sample_episodes_per_task cannot exceed "
                             "memory_episodes_per_task")
        return effective

    _number(effective["coef"], "coef")
    if effective["importance_mode"] not in IMPORTANCE_MODES:
        raise ValueError(f"continual_method.importance_mode must be one of {IMPORTANCE_MODES}")
    _number(effective["importance_decay"], "importance_decay", upper=1.0)
    _integer(effective["importance_episodes"], "importance_episodes")
    _integer(effective["importance_steps"], "importance_steps")
    _integer(effective["importance_stride"], "importance_stride")
    _boolean(effective["normalize_importance"], "normalize_importance")
    if name == "mas":
        _boolean(effective["normalize_task"], "normalize_task")
    return effective
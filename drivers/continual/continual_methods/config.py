"""Pure validation for the independent ``continual_method`` protocol field.

The field is deliberately separate from ``method`` (the action-preference
families such as IGAPR/TKPR/CPR) so a continual-learning baseline and a
preference method cannot be enabled in the same run by accident.
"""
from math import isfinite

NAMES = ("ewc", "mas", "agem", "macpro", "gac")
IMPORTANCE_MODES = ("online", "last", "multi")
MACPRO_EVAL_MODES = ("ctde", "oracle", "random_head")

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
    "gac": dict(name="gac", capacity=10000, batch_size=64, rho=0.5, weight=1.0),
    "ewc": dict({"name": "ewc", "coef": 10000.0}, **IMPORTANCE_DEFAULTS),
    "mas": dict({"name": "mas", "coef": 10000.0, "normalize_task": True},
                **IMPORTANCE_DEFAULTS),
    "agem": dict({"name": "agem", "memory_episodes_per_task": 8,
                  "sample_episodes_per_task": 2}),
    "macpro": dict(
        name="macpro",
        reg=True,
        reg_coef=500.0,
        reset_head=False,
        z_dim=32,
        probe_nepisode=20,
        probing_buffer_size=5000,
        probing_batch_size=32,
        enc_heads=3,
        enc_depth=6,
        rec_coef=1.0,
        contrastive_coef_global=0.1,
        contrastive_coef_individual=0.1,
        approx_coef=1.0,
        update_probing_interval=1000,
        save_head_interval=10000,
        identify_on_switch=True,
        identify_episodes=32,
        identify_radius_scale=1.5,
        eval_mode="ctde",
    ),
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
    if name == "gac":
        _integer(effective["capacity"], "capacity")
        _integer(effective["batch_size"], "batch_size")
        _number(effective["rho"], "rho")
        _number(effective["weight"], "weight")
        return effective

    if name == "agem":
        _integer(effective["memory_episodes_per_task"], "memory_episodes_per_task")
        _integer(effective["sample_episodes_per_task"], "sample_episodes_per_task")
        if effective["sample_episodes_per_task"] > effective["memory_episodes_per_task"]:
            raise ValueError("continual_method.sample_episodes_per_task cannot exceed "
                             "memory_episodes_per_task")
        return effective

    if name == "macpro":
        _boolean(effective["reg"], "reg")
        _number(effective["reg_coef"], "reg_coef")
        _boolean(effective["reset_head"], "reset_head")
        _integer(effective["z_dim"], "z_dim")
        _integer(effective["probe_nepisode"], "probe_nepisode", minimum=0)
        _integer(effective["probing_buffer_size"], "probing_buffer_size")
        _integer(effective["probing_batch_size"], "probing_batch_size")
        _integer(effective["enc_heads"], "enc_heads")
        _integer(effective["enc_depth"], "enc_depth")
        _number(effective["rec_coef"], "rec_coef")
        _number(effective["contrastive_coef_global"], "contrastive_coef_global")
        _number(effective["contrastive_coef_individual"], "contrastive_coef_individual")
        _number(effective["approx_coef"], "approx_coef")
        _integer(effective["update_probing_interval"], "update_probing_interval")
        _integer(effective["save_head_interval"], "save_head_interval")
        _boolean(effective["identify_on_switch"], "identify_on_switch")
        _integer(effective["identify_episodes"], "identify_episodes")
        _number(effective["identify_radius_scale"], "identify_radius_scale", positive=True)
        if effective["eval_mode"] not in MACPRO_EVAL_MODES:
            raise ValueError(f"continual_method.eval_mode must be one of {MACPRO_EVAL_MODES}")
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
"""Protocol schema for the MACPro Marines / SZ continual sequences."""
from math import isfinite

import macpro_maps
from common.exploration import epsilon_on_switch
from continual_methods import validate_continual_method

ALGORITHMS = ("vdn", "vdn_1ff", "vdn_1ff_128")
METHODS = ("baseline", "topk_preference")

EVALUATION_DEFAULTS = dict(seeds=[91101, 91102], episodes_per_seed=16, interval=25000,
                           task_seed_stride=0)

ACTION_SET_DEFAULTS = dict(batch_episodes=8, success_episodes=100,
                           seed_offsets=[301001, 302001, 303001, 304001],
                           attempts_per_seed=125, probe_episodes_per_seed=0, margin=0.0)

TOPK_DEFAULTS = dict(weight=1.0, temperature=1.0, min_gap=0.5, q_scale_floor=0.1, k=1)

SUPPORTED_KEYS = {"id", "group", "tasks", "stages", "epsilon_on_switch",
                  "replay_on_switch", "sc2_game_version", "evaluation", "action_set",
                  "topk_preference", "continual_method", "buffer_size", "description"}


def _positive_integer(value):
    return type(value) is int and value > 0


def _valid_seeds(seeds):
    return (isinstance(seeds, list) and bool(seeds)
            and all(type(seed) is int and 0 <= seed < 2 ** 31 for seed in seeds)
            and len(set(seeds)) == len(seeds))


def _settings(values, defaults, required=()):
    if not isinstance(values, dict) or values.keys() - (defaults.keys() | set(required)):
        raise ValueError("unknown or malformed MACPro protocol setting")
    return {**defaults, **values}


def validate(protocol, algorithm, method):
    """Validate the shared task file; the two methods differ only by CLI selection.

    Both VDN-FT and VDN-IGAPR read the same file, so task order, step budgets,
    seeds and evaluation settings cannot drift between them.
    """
    if not isinstance(protocol, dict):
        raise ValueError("protocol must be a JSON object")
    unknown = set(protocol) - SUPPORTED_KEYS
    if unknown:
        raise ValueError(f"unknown MACPro protocol keys: {sorted(unknown)}")
    group = protocol.get("group")
    if group not in macpro_maps.SEQUENCES:
        raise ValueError(f"group must be one of {sorted(macpro_maps.SEQUENCES)}")
    if algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ALGORITHMS}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}; VDN-FT is 'baseline', IGAPR is 'topk_preference'")

    expected = macpro_maps.sequence(group)
    tasks = protocol.get("tasks")
    if not isinstance(tasks, list) or tuple(tasks) != expected:
        raise ValueError(f"MACPro {group} tasks must be exactly {list(expected)} in that order")
    stages = protocol.get("stages")
    if not isinstance(stages, list) or len(stages) != len(tasks):
        raise ValueError("stages must contain exactly one entry per task")
    for stage, task in zip(stages, tasks):
        if not isinstance(stage, dict) or set(stage) != {"task", "steps"}:
            raise ValueError("each stage needs only a task and a positive integer step budget")
        if stage["task"] != task:
            raise ValueError("stages must follow the MACPro task order")
        if not _positive_integer(stage["steps"]):
            raise ValueError("stage steps must be a positive integer")
    sizes = macpro_maps.check_group(tasks)

    replay = protocol.get("replay_on_switch", "ft")
    if replay not in ("ft", "er"):
        raise ValueError("MACPro sequences support FT or task-balanced ER")
    continual = protocol.get("continual_method")
    if continual is not None:
        continual = validate_continual_method(continual)
    if (continual or replay == "er") and method != "baseline":
        raise ValueError("MACPro continual baselines require --method baseline")
    if continual and replay != "ft":
        raise ValueError("EWC, MAS and A-GEM require FT replay")
    exploration = epsilon_on_switch(protocol)

    evaluation = _settings(protocol.get("evaluation", {}), EVALUATION_DEFAULTS)
    if (not _valid_seeds(evaluation["seeds"]) or not _positive_integer(evaluation["episodes_per_seed"])
            or type(evaluation["interval"]) is not int or evaluation["interval"] < 0
            or type(evaluation["task_seed_stride"]) is not int or evaluation["task_seed_stride"] < 0):
        raise ValueError("evaluation needs unique seeds, a positive episode count "
                         "and nonnegative interval / task_seed_stride")

    action_set = _settings(protocol.get("action_set", {}), ACTION_SET_DEFAULTS)
    for key in ("batch_episodes", "success_episodes", "attempts_per_seed"):
        if not _positive_integer(action_set[key]):
            raise ValueError(f"action_set.{key} must be a positive integer")
    if type(action_set["probe_episodes_per_seed"]) is not int or action_set["probe_episodes_per_seed"] < 0:
        raise ValueError("action_set.probe_episodes_per_seed must be a nonnegative integer")
    if not _valid_seeds(action_set["seed_offsets"]) or len(action_set["seed_offsets"]) < 2:
        raise ValueError("action_set.seed_offsets requires at least two unique seeds")
    if not isinstance(action_set["margin"], (int, float)) or not isfinite(action_set["margin"]) \
            or action_set["margin"] < 0:
        raise ValueError("action_set.margin must be finite and nonnegative")

    ranking = {}
    if method == "topk_preference":
        options = _settings(protocol.get("topk_preference", {}), TOPK_DEFAULTS)
        if not _positive_integer(options["k"]):
            raise ValueError("topk_preference.k must be a positive integer")
        if options["k"] >= sizes["n_actions"] - 1:
            raise ValueError(f"topk_preference.k must be at most n_actions - 1 ({sizes['n_actions'] - 1})")
        for key in ("weight", "temperature", "min_gap", "q_scale_floor"):
            value = options[key]
            if not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
                raise ValueError(f"topk_preference.{key} must be finite and nonnegative")
        if options["temperature"] == 0 or options["q_scale_floor"] == 0:
            raise ValueError("topk_preference temperature and q_scale_floor must be positive")
        ranking["topk_preference"] = options
    elif protocol.get("topk_preference") is not None:
        # One task file feeds both methods; VDN-FT ignores the IGAPR block.
        _settings(protocol["topk_preference"], TOPK_DEFAULTS)

    buffer_size = protocol.get("buffer_size", 5000)
    if not _positive_integer(buffer_size) or buffer_size < 32:
        raise ValueError("buffer_size must be an integer of at least one batch (32)")

    if replay == "er" and buffer_size // len(tasks) < 16:
        raise ValueError("MACPro ER needs capacity for half a batch per task")
    if continual:
        ranking["continual_method"] = continual

    return dict(protocol, algorithm=algorithm, method=method, tasks=tasks, stages=stages,
                group=group, sizes=sizes, evaluation=evaluation, action_set=action_set,
                epsilon_on_switch=exploration, replay_on_switch=replay, buffer_size=buffer_size,
                **ranking)
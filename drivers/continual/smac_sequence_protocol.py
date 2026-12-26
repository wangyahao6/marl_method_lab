"""Protocol schema for the SMACSequence Marines / SZ continual sequences."""
from math import isfinite

import smac_sequence_maps
from common.pear import CPR_MARGIN_DEFAULTS, TOPK_DEFAULTS
from common.pear import (METHOD as IGAPR_METHOD, pear_settings, evaluation_policy,
                         validate_episode_selection)
from common.exploration import epsilon_on_switch
from continual_methods import validate_continual_method
from common.value_cloning import (
    DEFAULTS as VALUE_CLONING_DEFAULTS,
    METHOD as VALUE_CLONING_METHOD,
    validate_settings as validate_value_cloning,
)

QMIX_ALGORITHMS = ("qmix_macpro_attn", "qmix_attn")
ALGORITHMS = (*QMIX_ALGORITHMS, "vdn", "vdn_1ff")

PREFERENCE_METHODS = ("topk_preference", IGAPR_METHOD, VALUE_CLONING_METHOD)
METHODS = ("baseline", *PREFERENCE_METHODS)

EVALUATION_DEFAULTS = dict(seeds=[91101, 91102], episodes_per_seed=16, interval=25000,
                           task_seed_stride=0)

ACTION_SET_DEFAULTS = dict(batch_episodes=8, batch_episodes_per_task=8, success_episodes=100,
                           seed_offsets=[301001, 302001, 303001, 304001],
                           attempts_per_seed=125, probe_episodes_per_seed=0, margin=0.0)

PREFERENCE_DEFAULTS = {
    "topk_preference": TOPK_DEFAULTS,
    IGAPR_METHOD: CPR_MARGIN_DEFAULTS,
    VALUE_CLONING_METHOD: VALUE_CLONING_DEFAULTS,
}

SUPPORTED_KEYS = {"save_prefix_replay", "prefix_only", "fork_from", "pear_validation", "final_seeds", "reference_validation", "final_evaluation", "architecture", "pin_pre_gru_layers", "pin_minimal", "id", "group", "tasks", "stages", "epsilon_on_switch",
                  "replay_on_switch", "er_history_episodes_per_task", "sc2_game_version", "evaluation", "action_set",
                  *PREFERENCE_METHODS, "continual_method", "buffer_size", "description"}


def _positive_integer(value):
    return type(value) is int and value > 0


def _valid_seeds(seeds):
    return (isinstance(seeds, list) and bool(seeds)
            and all(type(seed) is int and 0 <= seed < 2 ** 31 for seed in seeds)
            and len(set(seeds)) == len(seeds))


def _settings(values, defaults, required=()):
    if not isinstance(values, dict) or values.keys() - (defaults.keys() | set(required)):
        raise ValueError("unknown or malformed SMACSequence protocol setting")
    return {**defaults, **values}


GENERATED = {"ts4": tuple("ABCD"), "ts5_var": tuple("ABCDE")}


def roster(protocol, task):
    team = protocol["teams"][task]
    if protocol["group"] == "ts5_var":
        return dict(ally=team, enemy=team)
    return team


def validate(protocol, algorithm, method):
    """Validate the task sequence and settings for the selected method."""
    if not isinstance(protocol, dict):
        raise ValueError("protocol must be a JSON object")
    allowed = SUPPORTED_KEYS | {"teams", "phase_boundary"} if protocol.get("group") in GENERATED else SUPPORTED_KEYS
    unknown = set(protocol) - allowed
    if unknown:
        raise ValueError(f"unknown SMACSequence protocol keys: {sorted(unknown)}")
    if protocol.get("architecture", "padding") not in ("padding", "pin"):
        raise ValueError("architecture must be padding or pin")
    if "pin_pre_gru_layers" in protocol:
        depth = protocol["pin_pre_gru_layers"]
        if protocol.get("architecture") != "pin" or type(depth) is not int or depth not in (1, 3):
            raise ValueError("pin_pre_gru_layers requires architecture=pin and value 1 or 3")
    if "pin_minimal" in protocol:
        minimal = protocol["pin_minimal"]
        if (protocol.get("architecture") != "pin" or type(minimal) is not bool
                or (minimal and "pin_pre_gru_layers" in protocol)):
            raise ValueError("pin_minimal requires architecture=pin and bool; true cannot be combined with pin_pre_gru_layers")
    group = protocol.get("group")
    variable = group in GENERATED
    if not variable and group not in smac_sequence_maps.SEQUENCES:
        raise ValueError(f"group must be one of {sorted(smac_sequence_maps.SEQUENCES)}")
    if algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ALGORITHMS}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")

    expected = GENERATED[group] if variable else smac_sequence_maps.sequence(group)
    tasks = protocol.get("tasks")
    if not isinstance(tasks, list) or tuple(tasks) != expected:
        raise ValueError(f"SMACSequence {group} tasks must be exactly {list(expected)} in that order")
    stages = protocol.get("stages")
    if not isinstance(stages, list) or len(stages) != len(tasks):
        raise ValueError("stages must contain exactly one entry per task")
    for stage, task in zip(stages, tasks):
        if not isinstance(stage, dict) or set(stage) != {"task", "steps"}:
            raise ValueError("each stage needs only a task and a positive integer step budget")
        if stage["task"] != task:
            raise ValueError("stages must follow the SMACSequence task order")
        if not _positive_integer(stage["steps"]):
            raise ValueError("stage steps must be a positive integer")
    if variable:
        if protocol.get("phase_boundary") != "cumulative":
            raise ValueError("SMACv2 variable sequences use cumulative phase boundaries")
        teams = protocol.get("teams")
        if not isinstance(teams, dict) or set(teams) != set(tasks):
            raise ValueError("expected one composition per stage")
        counts = []
        for task in tasks:
            sides = roster(protocol, task)
            if not isinstance(sides, dict) or set(sides) != {"ally", "enemy"}:
                raise ValueError("expected ally and enemy compositions")
            for team in sides.values():
                if (not isinstance(team, list) or len(team) != 3 or
                        any(type(x) is not int or x < 0 for x in team) or not sum(team)):
                    raise ValueError("expected nonempty [Stalker, Zealot, Colossus] counts")
            counts.append((sum(sides["ally"]), sum(sides["enemy"])))
        agents, enemies = map(max, zip(*counts))
        sizes = dict(max_agents=agents, max_enemies=enemies, n_actions=6+enemies)
    else:
        sizes = smac_sequence_maps.check_group(tasks)

    replay = protocol.get("replay_on_switch", "ft")
    if replay not in ("ft", "er"):
        raise ValueError("SMACSequence sequences support FT or task-balanced ER")
    er_cap = protocol.get("er_history_episodes_per_task")
    if er_cap is not None:
        if replay != "er":
            raise ValueError("er_history_episodes_per_task requires replay_on_switch=er")
        if not _positive_integer(er_cap):
            raise ValueError("er_history_episodes_per_task must be a positive integer")
    continual = protocol.get("continual_method")
    if continual is not None:
        continual = validate_continual_method(continual)
    if (continual or replay == "er") and method != "baseline":
        raise ValueError("SMACSequence continual baselines require --method baseline")
    if algorithm in QMIX_ALGORITHMS and continual and continual["name"] not in ("macpro", "ewc", "agem", "gac"):
        raise ValueError("Continual regularizer helpers require VDN.")
    if continual and replay != "ft":
        raise ValueError("EWC, MAS and A-GEM require FT replay")
    exploration = epsilon_on_switch(protocol)

    evaluation = _settings(protocol.get("evaluation", {}), EVALUATION_DEFAULTS)
    if (not _valid_seeds(evaluation["seeds"]) or not _positive_integer(evaluation["episodes_per_seed"])
            or type(evaluation["interval"]) is not int or evaluation["interval"] < 0
            or type(evaluation["task_seed_stride"]) is not int or evaluation["task_seed_stride"] < 0):
        raise ValueError("evaluation needs unique seeds, a positive episode count "
                         "and nonnegative interval / task_seed_stride")

    action_set = _settings(protocol.get("action_set", {}), ACTION_SET_DEFAULTS,
                           required=("episode_selection", "td_return_window"))
    default_selection = "td_top_return" if method in (IGAPR_METHOD, VALUE_CLONING_METHOD) else "win_only"
    action_set = validate_episode_selection(action_set, default_selection=default_selection)
    for key in ("batch_episodes", "batch_episodes_per_task", "success_episodes", "attempts_per_seed"):
        if not _positive_integer(action_set[key]):
            raise ValueError(f"action_set.{key} must be a positive integer")
    if type(action_set["probe_episodes_per_seed"]) is not int or action_set["probe_episodes_per_seed"] < 0:
        raise ValueError("action_set.probe_episodes_per_seed must be a nonnegative integer")
    if not _valid_seeds(action_set["seed_offsets"]) or len(action_set["seed_offsets"]) < 2:
        raise ValueError("action_set.seed_offsets requires at least two unique seeds")
    if not isinstance(action_set["margin"], (int, float)) or not isfinite(action_set["margin"]) \
            or action_set["margin"] < 0:
        raise ValueError("action_set.margin must be finite and nonnegative")

    if "pear_validation" in protocol:
        protocol = dict(protocol)
        legacy = protocol.pop("pear_validation")
        if "reference_validation" in protocol:
            raise ValueError("choose a single reference validation block")
        if legacy:
            protocol["reference_validation"] = dict(legacy, version=1, comparison="ge")
    if "final_seeds" in protocol and "final_evaluation" in protocol:
        raise ValueError("choose a single final evaluation block")
    if method == IGAPR_METHOD and "reference_validation" not in protocol:
        protocol = dict(protocol, reference_validation=dict(
            version=2, seeds=[92101, 92102, 92103, 92104], episodes_per_seed=32,
            comparison="ge", task_seed_stride=evaluation["task_seed_stride"]))
    policy = (protocol if method == IGAPR_METHOD
              else {k: v for k, v in protocol.items() if k != "reference_validation"})
    ranking = evaluation_policy(policy, evaluation, stages)
    for name, defaults in PREFERENCE_DEFAULTS.items():
        if name not in protocol and method != name:
            continue
        if name == VALUE_CLONING_METHOD:
            options = validate_value_cloning(protocol.get(name, {}))
            if method == name:
                ranking[name] = options
            continue
        if name == IGAPR_METHOD:
            options = pear_settings(protocol.get(name, {}), defaults)
            if options["k"] >= sizes["n_actions"] - 1:
                raise ValueError("invalid PEAR k")
            if method == name:
                ranking[name] = options
            continue
        options = _settings(protocol.get(name, {}), defaults)
        if method != name:
            continue
        if not _positive_integer(options["k"]) or options["k"] >= sizes["n_actions"] - 1:
            raise ValueError(f"{name}.k must be smaller than {sizes['n_actions'] - 1}")
        for key, value in options.items():
            if not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
                raise ValueError(f"{name}.{key} must be finite and nonnegative")
        if options["temperature"] == 0 or options["q_scale_floor"] == 0:
            raise ValueError(f"{name} temperature and q_scale_floor must be positive")
        ranking[name] = options

    buffer_size = protocol.get("buffer_size", 5000)
    if not _positive_integer(buffer_size) or buffer_size < 32:
        raise ValueError("buffer_size must be an integer of at least one batch (32)")

    if replay == "er" and er_cap is None and buffer_size // len(tasks) < 16:
        raise ValueError("SMACSequence ER needs capacity for half a batch per task")
    if continual:
        ranking["continual_method"] = continual

    return dict(policy, architecture=protocol.get("architecture", "padding"), algorithm=algorithm, method=method, tasks=tasks, stages=stages,
                group=group, sizes=sizes, evaluation=evaluation, action_set=action_set,
                epsilon_on_switch=exploration, replay_on_switch=replay, buffer_size=buffer_size,
                **ranking)

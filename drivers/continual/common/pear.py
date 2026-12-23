"""Shared PEAR settings. Each driver resolves its historical defaults before validation."""


from math import isfinite

METHOD = "tkpr_cpr_simple_truncated_softplus"
EPISODE_SELECTIONS = ("win_only", "all", "failure_only", "td_top_return")
DEFAULT_TD_RETURN_WINDOW = 1000


def validate_episode_selection(settings, *, default_selection="win_only"):
    """Resolve and validate episode_selection and td_return_window inside an action_set dict."""
    selection = settings.get("episode_selection")
    if selection is None:
        selection = default_selection
    if selection not in EPISODE_SELECTIONS:
        raise ValueError(f"action_set.episode_selection must be one of {EPISODE_SELECTIONS}")
    if "td_return_window" in settings and settings["td_return_window"] is not None:
        window = settings["td_return_window"]
    elif "td_return_window" in settings and settings["td_return_window"] is None:
        window = None
    else:
        window = DEFAULT_TD_RETURN_WINDOW if selection == "td_top_return" else None
    if window is not None and (type(window) is not int or window <= 0):
        raise ValueError("action_set.td_return_window must be a positive integer or None")
    return dict(settings, episode_selection=selection, td_return_window=window)


RANK_DEFAULTS = dict(weight=1.0, temperature=1.0, min_gap=0.5, q_scale_floor=0.1)
TOPK_DEFAULTS = dict(RANK_DEFAULTS, k=1)
CPR_MARGIN_DEFAULTS = dict(TOPK_DEFAULTS, margin=0.5)


def pear_settings(values, defaults, semantic_selector=None):
    """Resolve the same pair and loss settings for both environment drivers."""
    optional = {"positive_gap", "positive_top_k", "positive_selector", "good_gap"}
    if not isinstance(values, dict) or values.keys() - (defaults.keys() | optional):
        raise ValueError("unknown or malformed PEAR settings")
    options = {**defaults, **values}
    for key, value in options.items():
        if key == "positive_selector":
            if value not in ("max", "hysteresis"):
                raise ValueError("positive_selector must be max or hysteresis")
        elif key in ("k", "positive_top_k"):
            if type(value) is not int or value < 1:
                raise ValueError(f"{METHOD}.{key} must be a positive integer")
        elif (type(value) not in (int, float) or not isfinite(value) or value < 0
              or (key in ("temperature", "q_scale_floor") and value == 0)):
            raise ValueError(f"invalid {METHOD}.{key}")
    if "good_gap" in options and ("positive_gap" in options or semantic_selector):
        raise ValueError("good_gap selects cross-group pairs exclusively")
    if "positive_gap" in options:
        if not 0 < options["positive_gap"] <= options["min_gap"] or semantic_selector:
            raise ValueError("Set requires 0 < positive_gap <= min_gap and no semantic selector")
    elif "positive_top_k" in options or "positive_selector" in options:
        raise ValueError("positive_top_k and positive_selector require positive_gap")
    return options


def task_block(protocol, task, settings):
    order = list(dict.fromkeys(stage["task"] for stage in protocol["stages"]))
    stride = settings.get("task_seed_stride", protocol["evaluation"]["task_seed_stride"])
    offset = order.index(task) * stride
    return dict(seeds=[seed + offset for seed in settings["seeds"]],
                episodes_per_seed=settings["episodes_per_seed"])


def evaluation_policy(protocol, evaluation, stages):
    """No block means historical reporting seeds and strict improvement."""
    if "pear_validation" in protocol:
        raise ValueError("migrate pear_validation explicitly to reference_validation version 2")
    context = dict(evaluation=evaluation, stages=stages)
    tasks = {stage["task"] for stage in stages}

    def effective(block):
        return {s for task in tasks for s in task_block(context, task, block)["seeds"]}

    occupied = effective(dict(evaluation, seeds=evaluation["seeds"] + (evaluation.get("focus_seeds") or [])))
    result = {}
    for key in ("reference_validation", "final_evaluation"):
        if key not in protocol:
            continue
        raw = protocol[key]
        allowed = {"seeds", "episodes_per_seed", "task_seed_stride"}
        if not isinstance(raw, dict):
            raise ValueError(f"{key} must be an object")
        if key == "reference_validation":
            allowed.update(("version", "comparison"))
            if raw.get("version") not in (1, 2) or raw.get("comparison") not in ("gt", "ge"):
                raise ValueError("reference_validation requires version 1 or 2 and explicit gt or ge")
        seeds = raw.get("seeds")
        stride = raw.get("task_seed_stride", evaluation["task_seed_stride"])
        if (raw.keys() - allowed or not isinstance(seeds, list) or not seeds
                or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds)
                or type(raw.get("episodes_per_seed")) is not int or raw["episodes_per_seed"] <= 0
                or type(stride) is not int or stride < 0):
            raise ValueError(f"invalid {key} seeds, episodes or stride")
        block = dict(raw, task_seed_stride=stride)
        used = effective(block)
        if used & occupied or min(used) < 0 or max(used) >= 2**31:
            raise ValueError(f"{key} seeds must be valid and disjoint across evaluation purposes")
        occupied.update(used)
        result[key] = block
    return result

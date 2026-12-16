"""Configuration for the standalone VDN action-set sequence."""
from math import isfinite

from common.exploration import epsilon_on_switch
from continual_methods import validate_continual_method

CPR_MARGIN_METHODS = ("tkpr_cpr_simple_hinge", "tkpr_cpr_simple_truncated_softplus")
CPR_SIMPLE_METHODS = ("tkpr_cpr_simple", *CPR_MARGIN_METHODS)
TOPK_VARIANTS = (*CPR_SIMPLE_METHODS, "topk_preference_weighted", "topk_preference_high_regret", "tkpr_refresh", "tkpr_k1_gap0", "tkpr_cpr")
FORK_ROLES = ("prefix", "keep", "release", "shared-prefix", "shared-branch", "pair-reference")

ALGORITHMS = ("vdn", "vdn_1ff", "vdn_1ff_128")
ASPR_MAX_METHODS = ("aspr_max_preference", "action_set_preference")
SELECTED_METHODS = ("shapley_selected_frpr", "random_selected_frpr")
RANK_METHODS = ("full_rank_preference", "full_rank_preference_relu", "full_rank_preference_unfiltered",
                "full_rank_preference_raw", "full_rank_preference_raw_loss", "top1_preference",
                "top1_max_preference", "top1_unfiltered_preference", "topk_preference", *TOPK_VARIANTS,
                "aspr_preference", "aspr_3g_preference", "aspr_3g_adjacent_preference", "aspr_4g_preference")
PAIR_STRUCTURES = {f"pair_structure_{selection}": selection for selection in (
    "k1", "adjacent", "k1_adjacent", "frpr", "random_n_minus_1", "random_2n_minus_3", "random_2n_minus_3_matched")}
PAIR_RATIOS = {f"pair_ratio_{percent}": percent for percent in (0, 20, 40, 60, 80, 100)}
PAIR_DISTANCE = {f"pair_distance_{selection}": selection for selection in (
    "k1", "near", "mid", "far", "far_mid", "random_matched", "maxgap")}
PAIR_GAP_FAR_MID = {f"pair_gap_far_mid_{selection}": f"far_mid_{selection}"
                    for selection in ("unfiltered", "filtered")}
PAIR_GAP_MATCHED = {"pair_gap_matched_non_top1": "gap_matched_non_top1"}
PAIR_TC = {f"pair_tc_{level}": level for level in ("low", "medium", "high", "k1")}
PAIR_ABLATIONS = {"tc_coverage": PAIR_TC, "pair_structure": PAIR_STRUCTURES, "pair_ratio": PAIR_RATIOS,
                  "pair_structure_gap05": PAIR_STRUCTURES, "pair_distance": PAIR_DISTANCE,
                  "pair_gap_far_mid": PAIR_GAP_FAR_MID, "pair_gap_matched": PAIR_GAP_MATCHED}
PAIR_METHODS = {**PAIR_STRUCTURES, **PAIR_RATIOS, **PAIR_DISTANCE, **PAIR_GAP_FAR_MID,
                **PAIR_GAP_MATCHED, **PAIR_TC}
PAIR_DEFAULTS = dict(weight=1.0, temperature=1.0, min_gap=0, q_scale_floor=0.1, pair_seed=3535)
PAIR_GAP05_DEFAULTS = dict(PAIR_DEFAULTS, min_gap=0.5)
PAIR_DISTANCE_DEFAULTS = dict(PAIR_DEFAULTS, extra_min_gap=0)
PAIR_EXTRA_GAP_DEFAULTS = dict(PAIR_DEFAULTS, extra_min_gap=0.5)
RANK_POSITION_METHODS = {"tkpr_r2": 2, "tkpr_r3": 3}
HISTORY_RANK_METHODS = (*RANK_METHODS, *SELECTED_METHODS, *RANK_POSITION_METHODS)
PREFERENCE_RANK_METHODS = (*HISTORY_RANK_METHODS, *PAIR_METHODS)
RANK_DEFAULTS = dict(weight=1.0, temperature=1.0, min_gap=0.5, q_scale_floor=0.1)
ASPR_GROUP_DEFAULTS = {"aspr_3g_adjacent_preference": dict(RANK_DEFAULTS, group_count=3, min_gap=0.0),
                       "aspr_3g_preference": dict(RANK_DEFAULTS, group_count=3),
                       "aspr_4g_preference": dict(RANK_DEFAULTS, group_count=4)}
FRPR_RAW_DEFAULTS = dict(weight=1.0, temperature=1.0, min_gap_raw=0.1)
FRPR_RAW_LOSS_DEFAULTS = dict(RANK_DEFAULTS)
TOPK_DEFAULTS = dict(RANK_DEFAULTS, k=1)
TOPK_WEIGHTED_DEFAULTS = TOPK_DEFAULTS
CPR_MARGIN_DEFAULTS = dict(TOPK_DEFAULTS, margin=0.5)
CPR_DEFAULTS = dict(TOPK_WEIGHTED_DEFAULTS, reference_confidence_threshold=0.5,
                    reference_switch_margin=0.1, task_gate_tolerance=0.05)
TOPK_HIGH_REGRET_DEFAULTS = dict(TOPK_WEIGHTED_DEFAULTS, hr_threshold=0.5,
                               hr_weight=1.0, hr_temperature=1.0)
RANK_RELU_DEFAULTS = {key: value for key, value in RANK_DEFAULTS.items() if key != "temperature"}
TOP1_MAX_DEFAULTS = dict(RANK_RELU_DEFAULTS, margin=0.0)
FRPR_UNFILTERED_DEFAULTS = {key: value for key, value in RANK_DEFAULTS.items() if key != "min_gap"}
TOP1_UNFILTERED_DEFAULTS = FRPR_UNFILTERED_DEFAULTS
DEFAULTS = dict(weight=1.0, margin=0.0, batch_episodes=8, success_episodes=100,
                seed_offsets=[301001, 302001, 303001, 304001], attempts_per_seed=125,
                delta_candidates_by_task={}, second_gap_quantile=None, probe_episodes_per_seed=0)
EVAL_DEFAULTS = dict(seeds=[91101, 91102], episodes_per_seed=16, interval=25000,
                     focus_seeds=None, focus_episodes_per_seed=None, task_seed_stride=0)


REFERENCE_VALIDATION_DEFAULTS = dict(seeds=[97101, 97102], episodes_per_seed=32, comparison="gt")


def reference_validation_settings(protocol, task):
    settings = protocol["reference_validation"]
    order = list(dict.fromkeys(stage["task"] for stage in protocol["stages"]))
    offset = order.index(task) * protocol["evaluation"]["task_seed_stride"]
    return dict(seeds=[seed + offset for seed in settings["seeds"]],
                episodes_per_seed=settings["episodes_per_seed"])


def validate_reference_validation(protocol, method, evaluation, stages):
    if method not in CPR_SIMPLE_METHODS:
        return {}
    settings = settings_with_defaults(protocol.get("reference_validation", {}), REFERENCE_VALIDATION_DEFAULTS)
    if (not valid_seeds(settings["seeds"]) or not positive_integer(settings["episodes_per_seed"])
            or settings["comparison"] not in ("gt", "ge")):
        raise ValueError("reference_validation requires unique seeds, a positive episode count, and gt or ge")
    candidate = dict(reference_validation=settings, evaluation=evaluation, stages=stages)
    tasks = list(dict.fromkeys(stage["task"] for stage in stages))
    seeds = {seed for task in tasks for seed in reference_validation_settings(candidate, task)["seeds"]}
    test_seeds = {seed + i * evaluation["task_seed_stride"] for i in range(len(tasks))
                  for seed in evaluation["seeds"] + (evaluation["focus_seeds"] or [])}
    if seeds & test_seeds or not all(0 <= seed < 2**31 for seed in seeds):
        raise ValueError("effective reference validation seeds must be valid and disjoint from evaluation seeds")
    return {"reference_validation": settings}


def nonnegative(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def positive_integer(value):
    return type(value) is int and value > 0


def settings_with_defaults(values, defaults, required=()):
    if not isinstance(values, dict) or values.keys() - (defaults.keys() | set(required)):
        raise ValueError("unknown or malformed action-set protocol settings")
    return {**defaults, **values}


def validate(protocol, algorithm, method):
    if algorithm not in ALGORITHMS or method not in ("baseline", *ASPR_MAX_METHODS, *PREFERENCE_RANK_METHODS):
        raise ValueError("vdn_action_set requires shared recurrent VDN and a supported preference method or baseline")
    if not isinstance(protocol, dict):
        raise ValueError("protocol must be a JSON object")
    if type(protocol.get("save_final_replay", False)) is not bool:
        raise ValueError("save_final_replay must be a boolean")
    replay = protocol.get("replay_on_switch", "ft")
    if replay != "ft" and (replay != "er" or method != "baseline"):
        raise ValueError("vdn_action_set uses FT replay, with ER supported for the baseline")
    continual = protocol.get("continual_method")
    if continual is not None:
        continual = validate_continual_method(continual)
        if replay != "ft":
            raise ValueError("continual_method baselines require replay_on_switch=ft")
        if algorithm not in ("vdn", "vdn_1ff", "vdn_1ff_128"):
            raise ValueError("continual_method baselines are implemented for the shared VDN "
                             "agent only (vdn/vdn_1ff/vdn_1ff_128)")
        if method != "baseline" and not protocol.get("full_shared_prefix"):
            raise ValueError("continual_method is an independent baseline and requires "
                             "--method baseline; action-preference methods cannot be combined with it")
        if any(protocol.get(key) for key in
               ("pair_ablation_experiment", "fixed_reference_history", "own_policy_history")):
            raise ValueError("continual_method cannot be combined with pair/fixed-reference protocols")
    if protocol.get("optimizer", "rmsprop") not in ("rmsprop", "adam"):
        raise ValueError("optimizer must be rmsprop or adam")
    interval = protocol.get("gradient_monitor_interval", 0)
    if type(interval) is not int or interval < 0:
        raise ValueError("gradient_monitor_interval must be a nonnegative integer")
    tasks = protocol.get("tasks")
    stages = protocol.get("stages")
    if not isinstance(tasks, dict) or not tasks or not isinstance(stages, list) or not stages:
        raise ValueError("protocol requires named Protoss tasks and a nonempty stage sequence")
    for task, roster in tasks.items():
        if not task or not isinstance(roster, dict) or set(roster) != {"ally", "enemy"}:
            raise ValueError(f"task {task!r} needs ally and enemy rosters")
        for side, counts in roster.items():
            if (not isinstance(counts, list) or len(counts) != 3
                    or any(type(n) is not int or n < 0 for n in counts) or sum(counts) != 5):
                raise ValueError(f"task {task!r} {side} must specify five units as [stalker, zealot, colossus]; "
                                 "changing team size changes the shared Agent inputs and/or action indices")
    for stage in stages:
        if (not isinstance(stage, dict) or set(stage) != {"task", "steps"}
                or not isinstance(stage["task"], str) or stage["task"] not in tasks
                or not positive_integer(stage["steps"])):
            raise ValueError("each stage needs a configured task and a positive integer step budget")

    if protocol.get("phase_boundary", "relative") not in ("relative", "cumulative"):
        raise ValueError("phase_boundary must be relative or cumulative")
    exploration = epsilon_on_switch(protocol)

    periodic_seen_tasks = protocol.get("periodic_seen_tasks", True)
    if type(periodic_seen_tasks) is not bool:
        raise ValueError("periodic_seen_tasks must be a boolean")
    evaluation = settings_with_defaults(protocol.get("evaluation", {}), EVAL_DEFAULTS)
    if (not valid_seeds(evaluation["seeds"]) or not positive_integer(evaluation["episodes_per_seed"])
            or type(evaluation["interval"]) is not int or evaluation["interval"] < 0):
        raise ValueError("evaluation needs unique seeds, a positive episode count, and a nonnegative interval")

    if (evaluation["focus_seeds"] is None) != (evaluation["focus_episodes_per_seed"] is None):
        raise ValueError("focus_seeds and focus_episodes_per_seed must be set together")
    if evaluation["focus_seeds"] is not None and (not valid_seeds(evaluation["focus_seeds"])
            or not positive_integer(evaluation["focus_episodes_per_seed"])):
        raise ValueError("invalid focus evaluation seeds or episode count")
    if type(evaluation["task_seed_stride"]) is not int or evaluation["task_seed_stride"] < 0:
        raise ValueError("task_seed_stride must be a nonnegative integer")

    refresh_defaults = (dict(batch_episodes_per_task=8, refresh_success_episodes=50)
                        if method == "tkpr_refresh" else
                        dict(batch_episodes_per_task=8) if method in CPR_SIMPLE_METHODS else {})
    settings = settings_with_defaults(protocol.get("action_set", {}),
                                      dict(DEFAULTS, **refresh_defaults), ("delta_by_task",))
    for key in ("weight", "margin"):
        if not nonnegative(settings[key]):
            raise ValueError(f"action_set.{key} must be finite and nonnegative")
    for key in ("batch_episodes", "success_episodes", "attempts_per_seed"):
        if not positive_integer(settings[key]):
            raise ValueError(f"action_set.{key} must be a positive integer")
    if method in CPR_SIMPLE_METHODS and (
            not positive_integer(settings["batch_episodes_per_task"]) or settings["batch_episodes_per_task"] != 8):
        raise ValueError(f"{method} requires batch_episodes_per_task=8")
    if method == "tkpr_refresh":
        for key in refresh_defaults:
            if not positive_integer(settings.get(key)):
                raise ValueError(f"action_set.{key} must be a positive integer")
        if settings["refresh_success_episodes"] > settings["success_episodes"]:
            raise ValueError("refresh_success_episodes exceeds success_episodes")
    if not valid_seeds(settings["seed_offsets"]) or len(settings["seed_offsets"]) < 2:
        raise ValueError("action_set.seed_offsets requires at least two unique seeds")
    deltas = settings.get("delta_by_task", {})
    if (not isinstance(deltas, dict) or deltas.keys() - tasks.keys()
            or any(not nonnegative(delta) for delta in deltas.values())):
        raise ValueError("action_set.delta_by_task requires finite nonnegative thresholds keyed by task")
    quantile = settings["second_gap_quantile"]
    if quantile is not None and (not nonnegative(quantile) or quantile > 1):
        raise ValueError("action_set.second_gap_quantile must be between 0 and 1")
    probes = settings["probe_episodes_per_seed"]
    if type(probes) is not int or probes < 0:
        raise ValueError("action_set.probe_episodes_per_seed must be a nonnegative integer")
    settings["delta_by_task"] = deltas
    candidates = settings["delta_candidates_by_task"]
    if (not isinstance(candidates, dict) or candidates.keys() - tasks.keys()
            or any(not isinstance(values, list) or any(not nonnegative(v) for v in values)
                   for values in candidates.values())):
        raise ValueError("action_set.delta_candidates_by_task requires lists of nonnegative thresholds keyed by task")
    ranking = {}
    for name in HISTORY_RANK_METHODS:
        if (method == name or name in protocol
                or (name == "full_rank_preference" and method in SELECTED_METHODS)
                or (name == "topk_preference" and method in RANK_POSITION_METHODS)):
            defaults = {
                **ASPR_GROUP_DEFAULTS,
                "full_rank_preference_relu": RANK_RELU_DEFAULTS,
                "full_rank_preference_unfiltered": FRPR_UNFILTERED_DEFAULTS,
                "full_rank_preference_raw": FRPR_RAW_DEFAULTS,
                "full_rank_preference_raw_loss": FRPR_RAW_LOSS_DEFAULTS,
                "top1_max_preference": TOP1_MAX_DEFAULTS,
                "topk_preference": TOPK_DEFAULTS,
                "tkpr_refresh": TOPK_WEIGHTED_DEFAULTS,
                "tkpr_cpr": CPR_DEFAULTS,
                "tkpr_cpr_simple": TOPK_WEIGHTED_DEFAULTS,
                **dict.fromkeys(CPR_MARGIN_METHODS, CPR_MARGIN_DEFAULTS),
                "tkpr_k1_gap0": dict(TOPK_WEIGHTED_DEFAULTS, min_gap=0.0),
                "topk_preference_weighted": TOPK_WEIGHTED_DEFAULTS,
                "topk_preference_high_regret": TOPK_HIGH_REGRET_DEFAULTS,
                "top1_unfiltered_preference": TOP1_UNFILTERED_DEFAULTS,
            }.get(name, RANK_DEFAULTS)
            if name in SELECTED_METHODS:
                defaults = ranking.get("full_rank_preference", RANK_DEFAULTS)
                options = settings_with_defaults(protocol.get(name, {}), defaults, (
                    "selection_k", "selection_ratio", "selection_seed", "shapley_results", "trace_pools"))
                config = {key: options.pop(key) for key in list(options) if key not in defaults}
                k, ratio = config.get("selection_k"), config.get("selection_ratio")
                sources, pools = config.get("shapley_results"), config.get("trace_pools", {})
                seed = config.get("selection_seed", 0)
                if (k is None) == (ratio is None) or (k is not None and not positive_integer(k)) or (
                        ratio is not None and (not nonnegative(ratio) or not 0 < ratio <= 1)):
                    raise ValueError(f"{name} needs exactly one positive selection_k or selection_ratio in (0, 1]")
                if (not isinstance(sources, list) or not sources
                        or any(not isinstance(path, str) or not path for path in sources)
                        or not valid_seeds([seed]) or not isinstance(pools, dict)
                        or set(pools) - {str(i) for i in range(len(stages))}
                        or any(not isinstance(path, str) or not path for path in pools.values())):
                    raise ValueError(f"Invalid {name} shapley_results, selection_seed, or trace_pools")
                if options != defaults:
                    raise ValueError(f"{name} inherits the FRPR loss settings from full_rank_preference")
                config["selection_seed"] = seed
                ranking[name] = dict(options, **config)
                continue
            if name in RANK_POSITION_METHODS:
                anchor_base = ranking["topk_preference"]
                if anchor_base["k"] != 1:
                    raise ValueError(f"{name} inherits settings from TKPR-K1")
                defaults = {key: value for key, value in anchor_base.items() if key != "k"}
                if settings_with_defaults(protocol.get(name, {}), defaults) != defaults:
                    raise ValueError(f"{name} must use the same loss settings as TKPR-K1")
            optional = (("positive_gap", "positive_top_k", "positive_selector", "good_gap")
                        if name == method == "tkpr_cpr_simple_truncated_softplus" else ())
            options = settings_with_defaults(protocol.get(name, {}), defaults, optional)
            for key, value in options.items():
                if key == "k":
                    if not positive_integer(value):
                        raise ValueError(f"{name}.k must be a positive integer")
                    if name in TOPK_VARIANTS and value != 1:
                        raise ValueError(f"{name}.k must be 1")
                    continue
                if key == "group_count":
                    if value != ASPR_GROUP_DEFAULTS[name]["group_count"]:
                        raise ValueError(f"{name}.group_count must match its method")
                    continue
                if key == "positive_top_k":
                    if not positive_integer(value):
                        raise ValueError(f"{name}.positive_top_k must be a positive integer")
                    continue
                if key == "positive_selector":
                    if value not in ("max", "hysteresis"):
                        raise ValueError(f"{name}.positive_selector must be 'max' or 'hysteresis'")
                    continue
                positive = key in ("temperature", "q_scale_floor", "hr_temperature")
                if not nonnegative(value) or (positive and value == 0):
                    bound = "positive" if positive else "nonnegative"
                    raise ValueError(f"{name}.{key} must be finite and {bound}")
            if "good_gap" in options and ("positive_gap" in options or protocol.get("igapr_pair_selection") is not None):
                raise ValueError("Good-1 grouping cannot be combined with Set or a semantic selector")
            if "positive_gap" in options:
                if (not 0 < options["positive_gap"] <= options["min_gap"]
                        or protocol.get("igapr_pair_selection") is not None):
                    raise ValueError("IGAPR-Set requires 0 < positive_gap <= min_gap and no semantic selector")
            elif "positive_top_k" in options or "positive_selector" in options:
                raise ValueError("positive_top_k and positive_selector require positive_gap")
            ranking[name] = options
    selection = protocol.get("igapr_pair_selection")
    if selection is not None and (
            method != "tkpr_cpr_simple_truncated_softplus"
            or selection not in ("afg", "three_family", "random_matched")):
        raise ValueError("igapr_pair_selection requires truncated Softplus IGAPR and a supported selector")
    rank_audit = protocol.get("rank_position_diagnostics", False)
    if type(rank_audit) is not bool or (rank_audit and
            (method not in ("topk_preference", *RANK_POSITION_METHODS) or ranking["topk_preference"]["k"] != 1)):
        raise ValueError("rank_position_diagnostics applies to TKPR-K1 and single-rank methods")
    experiment = protocol.get("pair_ablation_experiment")
    if experiment is not None or method in PAIR_METHODS:
        if not isinstance(experiment, str) or experiment not in PAIR_ABLATIONS:
            raise ValueError("pair ablation requires its own experiment protocol")
        methods = PAIR_ABLATIONS[experiment]
        if method not in ("full_rank_preference", *methods):
            raise ValueError("pair ablation requires its own experiment protocol and method")
        if experiment != "tc_coverage" and (algorithm != "vdn" or len(stages) != 3 or len({stage["task"] for stage in stages}) != 3):
            raise ValueError("pair ablation requires three distinct stages with shared VDN")
        for name in methods:
            if name != method and name not in protocol:
                continue
            if experiment == "pair_structure_gap05":
                expected = PAIR_GAP05_DEFAULTS
            elif experiment in ("pair_distance", "pair_gap_far_mid"):
                expected = (PAIR_EXTRA_GAP_DEFAULTS if name == "pair_gap_far_mid_filtered"
                            else PAIR_DISTANCE_DEFAULTS)
            elif experiment == "tc_coverage":
                gap = protocol.get(name, {}).get("min_gap", 0)
                if gap not in (0, .5):
                    raise ValueError("TC coverage min_gap must be 0 or 0.5")
                expected = dict(PAIR_DEFAULTS, min_gap=gap)
            else:
                expected = PAIR_DEFAULTS
            options = settings_with_defaults(protocol.get(name, {}), expected)
            if (any(not nonnegative(value) for value in options.values())
                    or any(options[key] != value for key, value in expected.items() if key != "pair_seed")
                    or not valid_seeds([options["pair_seed"]])):
                raise ValueError(f"{name} requires the fixed ablation settings and a valid pair_seed")
            ranking[name] = options
    if "igapr_fixed_starts" in protocol:
        if (not positive_integer(protocol["igapr_fixed_starts"])
                or method != "tkpr_cpr_simple_truncated_softplus" or ranking[method]["k"] != 1
                or any(protocol.get(key) for key in ("own_policy_history", "full_shared_prefix",
                       "pair_ablation_experiment", "igapr_pair_selection"))):
            raise ValueError("igapr_fixed_starts requires standalone Top-1 truncated Softplus and a positive count")
        settings.pop("success_episodes")  # No win quota or truncation in fixed-start memory.
    fixed = protocol.get("fixed_reference_history", False)
    if type(fixed) is not bool or (fixed and (
            method != "topk_preference" or ranking[method]["k"] != 1
            or protocol.get("pair_ablation_experiment") or protocol.get("full_shared_prefix"))):
        raise ValueError("fixed_reference_history is supported for native TKPR-K1 only")
    own_policy = protocol.get("own_policy_history", False)
    if type(own_policy) is not bool or (own_policy and (
            method not in CPR_SIMPLE_METHODS or fixed
            or protocol.get("pair_ablation_experiment") or protocol.get("full_shared_prefix"))):
        raise ValueError("own_policy_history requires a CPR-Simple branch from an archived pair-reference prefix")
    uses_sets = ((method in ASPR_MAX_METHODS and settings["weight"])
                 or (method == "aspr_preference" and ranking[method]["weight"]))
    if uses_sets and quantile is None:
        missing = {stage["task"] for stage in stages} - deltas.keys()
        if missing:
            raise ValueError(f"action_set.delta_by_task is missing {sorted(missing)}")
    extra = {"continual_method": continual} if continual is not None else {}
    return dict(protocol, algorithm=algorithm, method=method, evaluation=evaluation,
                periodic_seen_tasks=periodic_seen_tasks,
                action_set=settings, epsilon_on_switch=exploration, **ranking, **extra,
                **validate_reference_validation(protocol, method, evaluation, stages))


def validate_fork(protocol, role, parent):
    if protocol.get("igapr_fixed_starts") and role:
        raise ValueError("IGAPR-PI builds its own fixed starts from the first stage")
    if bool(parent) != (role in ("keep", "release", "shared-branch")):
        raise ValueError("keep, release and shared-branch require --parent; other roles take no parent")
    if protocol.get("continual_method") is not None:
        if role in ("keep", "release", "pair-reference"):
            raise ValueError("continual_method baselines use full shared-prefix branches only")
        if role in ("shared-prefix", "shared-branch") and not protocol.get("full_shared_prefix"):
            raise ValueError("continual_method shared prefixes require full_shared_prefix")
        if role == "shared-branch" and protocol["method"] != "baseline":
            raise ValueError("continual_method branches require --method baseline")
    method = protocol["method"]
    if protocol.get("fixed_reference_history") and role != "shared-branch":
        raise ValueError("fixed native K1 history requires a shared branch with its reference parent")
    if protocol.get("own_policy_history") and role != "shared-branch":
        raise ValueError("own_policy_history requires shared-branch and an explicit --parent")
    if role == "pair-reference":
        if method != "full_rank_preference" or not protocol.get("pair_ablation_experiment") or not protocol[method]["weight"]:
            raise ValueError("pair-reference requires enabled FRPR on a pair ablation protocol")
        return
    if method in PAIR_METHODS:
        if role != "shared-branch":
            raise ValueError("pair ablation branches require --preference-role shared-branch and the reference run as --parent")
        return
    if protocol.get("pair_ablation_experiment"):
        raise ValueError("pair ablation FRPR is used with --preference-role pair-reference")
    if role in ("shared-prefix", "shared-branch"):
        full = protocol.get("full_shared_prefix", False)
        er_branch = full and role == "shared-branch" and method == "baseline"
        if ((protocol.get("replay_on_switch", "ft") != "ft" and not er_branch)
                or len(protocol["stages"]) < 2):
            raise ValueError("a shared S prefix requires FT and at least two stages")
        if full and method not in ("baseline", "topk_preference", "tkpr_refresh", "tkpr_cpr", *CPR_SIMPLE_METHODS):
            raise ValueError("full shared prefix supports baseline, TKPR-K1, Refresh, CPR and CPR-Simple")
        if role == "shared-prefix" and (method not in RANK_METHODS or not protocol[method]["weight"]):
            raise ValueError("a shared prefix needs an enabled ranking method to collect old Q")
        if role == "shared-branch" and method not in ("baseline", *HISTORY_RANK_METHODS):
            raise ValueError("a shared branch supports the baseline and ranking methods")
        return
    if role:
        if method not in RANK_METHODS or not protocol[method]["weight"]:
            raise ValueError("preference forks require an enabled ranking method")
        stages = protocol["stages"]
        if stages[-1]["task"] not in {stage["task"] for stage in stages[:-1]}:
            raise ValueError("the final stage of a preference fork must revisit a trained task")


def training_protocol(protocol):
    """Exclude recording options that do not affect a saved training state."""
    return {key: value for key, value in protocol.items() if key not in ("periodic_seen_tasks", "save_final_replay")}


def matching_shared_protocol(parent, branch):
    parent, branch = training_protocol(parent), training_protocol(branch)
    if parent.get("full_shared_prefix") or branch.get("full_shared_prefix"):
        if not (parent.get("full_shared_prefix") and branch.get("full_shared_prefix")):
            return False
        def common(values):
            ignored = {"id", "method", "rank_position_diagnostics", "replay_on_switch", "reference_validation", *HISTORY_RANK_METHODS}
            result = {key: value for key, value in values.items() if key not in ignored}
            result["action_set"] = {key: value for key, value in result["action_set"].items()
                                    if key not in ("batch_episodes_per_task", "refresh_success_episodes")}
            return {"optimizer": "rmsprop", **result}
        return common(parent) == common(branch)

    def shared_settings(protocol):
        return {"optimizer": "rmsprop", **{key: value for key, value in protocol.items() if key not in ("method", "rank_position_diagnostics", "reference_validation")}}

    previous, requested = shared_settings(parent), shared_settings(branch)
    # A new branch method can supply its own settings when the prefix had no such method.
    method = branch["method"]
    if method in SELECTED_METHODS and "full_rank_preference" not in previous:
        previous["full_rank_preference"] = RANK_DEFAULTS
    if method not in previous and method in HISTORY_RANK_METHODS and method != parent["method"]:
        previous[method] = requested[method]
    return previous == requested


def valid_seeds(seeds):
    return (isinstance(seeds, list) and bool(seeds)
            and all(type(seed) is int and 0 <= seed < 2**31 for seed in seeds)
            and len(set(seeds)) == len(seeds))


def matching_pair_reference(parent, branch):
    """Compare the TD, environment and history settings across the two ablation protocols."""
    ignored = {"id", "method", "pair_ablation_experiment", "tc_mask_root", *PAIR_METHODS}
    return ({key: value for key, value in training_protocol(parent).items() if key not in ignored}
            == {key: value for key, value in training_protocol(branch).items() if key not in ignored})


def matching_fixed_reference_protocol(parent, branch):
    """Keep original FT training/environment settings; only the native K1 intervention differs."""
    ignored = {"id", "method", "pair_ablation_experiment", "fixed_reference_history", "topk_preference"}
    if branch.get("own_policy_history"):
        ignored |= {"own_policy_history", "igapr_pair_selection", "reference_validation", *CPR_SIMPLE_METHODS}
        branch = dict(branch, gradient_monitor_interval=parent.get("gradient_monitor_interval", 0),
                      action_set={key: value for key, value in branch["action_set"].items()
                                  if key != "batch_episodes_per_task"})

    def common(protocol):
        return {"optimizer": "rmsprop", **{k: v for k, v in training_protocol(protocol).items() if k not in ignored}}
    return common(parent) == common(branch)

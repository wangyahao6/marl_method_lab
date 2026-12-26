"""Launch the standard Level-Based Foraging continual sequence."""
import sys

from .common import DEFAULT_PROTOCOL, LEGACY_DEFAULT_PROTOCOL, ROOT, LaunchSpec, load_protocol


IGAPR = "tkpr_cpr_simple_truncated_softplus"
LBF_PROTOCOL = "configs/continual/action_preference/lbf/lbf_2m.json"


def build(args, parser, out, env):
    from common.pear import evaluation_policy, validate_episode_selection
    from common.value_cloning import METHOD as VALUE_CLONING_METHOD, validate_settings as validate_value_cloning

    architecture = getattr(args, "architecture", None)
    if args.algorithm not in ("vdn", "vdn_1ff", "qmix", "qmix_attn") or args.method not in (
        "baseline", IGAPR, VALUE_CLONING_METHOD
    ):
        parser.error(f"lbf requires vdn, qmix or qmix_attn and baseline, {IGAPR} or {VALUE_CLONING_METHOD}")
    if args.algorithm == "qmix_attn" and args.method == VALUE_CLONING_METHOD:
        parser.error("LBF Value Cloning currently supports standard VDN and standard QMIX")
    if architecture not in (None, "padding"):
        parser.error("LBF has fixed-width observations and supports the standard RNN (padding) only")
    if (args.map or args.steps is not None or args.set or args.parent or args.scenario):
        parser.error("lbf takes its sequence and settings from --protocol")
    path = LBF_PROTOCOL if args.protocol in (DEFAULT_PROTOCOL, LEGACY_DEFAULT_PROTOCOL) else args.protocol
    try:
        protocol = load_protocol(path)
        steps = [stage["steps"] for stage in protocol["stages"]]
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(f"invalid LBF protocol: {exc}")
    if not steps or any(type(value) is not int or value <= 0 for value in steps):
        parser.error("LBF requires a nonempty sequence of positive stage budgets")
    replay = args.replay_on_switch if args.replay_on_switch is not None else protocol.get("replay_on_switch", "ft")
    if replay != "ft" and (replay != "er" or args.method != "baseline"):
        parser.error("lbf uses FT for TD replay, with ER supported for the baseline")
    er_cap = (args.er_history_episodes_per_task
              if args.er_history_episodes_per_task is not None
              else protocol.get("er_history_episodes_per_task"))
    if er_cap is not None:
        if replay != "er":
            parser.error("er_history_episodes_per_task requires replay_on_switch=er")
        if type(er_cap) is not int or er_cap <= 0:
            parser.error("er_history_episodes_per_task must be a positive integer")
        protocol["er_history_episodes_per_task"] = er_cap
    if protocol.get("continual_method"):
        from continual_methods import validate_continual_method
        if args.method != "baseline" or replay != "ft":
            parser.error("LBF continual methods require baseline with FT replay")
        protocol["continual_method"] = validate_continual_method(protocol["continual_method"])
    protocol["replay_on_switch"] = replay
    if args.method == IGAPR:
        protocol.setdefault("reference_validation", dict(
            version=2, seeds=[97101, 97102, 97103, 97104], episodes_per_seed=32,
            task_seed_stride=100, comparison="ge"))
    elif args.method == VALUE_CLONING_METHOD:
        try:
            protocol["value_cloning"] = validate_value_cloning(protocol.get("value_cloning", {}))
        except ValueError as exc:
            parser.error(str(exc))
        protocol.pop("reference_validation", None)
    if isinstance(protocol.get("action_set"), dict):
        default_selection = "td_top_return" if args.method in (IGAPR, VALUE_CLONING_METHOD) else "win_only"
        try:
            protocol["action_set"] = validate_episode_selection(
                protocol["action_set"], default_selection=default_selection)
        except ValueError as exc:
            parser.error(str(exc))
    protocol.setdefault("final_evaluation", dict(seeds=[98101, 98102, 98103, 98104],
                                                    episodes_per_seed=32, task_seed_stride=100))
    try:
        protocol.update(evaluation_policy(protocol, protocol["evaluation"], protocol["stages"]))
    except (ValueError, KeyError, TypeError) as exc:
        parser.error(f"invalid LBF evaluation: {exc}")
    protocol.update(algorithm=args.algorithm, method=args.method, architecture="padding")
    env["MARL_PROTOCOL"] = str(out / "protocol.json")
    command = [sys.executable, str(ROOT / "drivers/continual/lbf_train.py"), "--seed", str(args.seed)]
    return LaunchSpec(command, env, dict(protocol=protocol, steps=sum(steps)))

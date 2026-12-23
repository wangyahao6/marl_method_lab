"""Public environment families -> existing driver keys stored in launch.json."""
from .common import DEFAULT_PROTOCOL, LEGACY_DEFAULT_PROTOCOL, load_protocol

FAMILIES = {
    "smac": ("smac", "smac_sequence"),
    "smacv2": ("continual", "vdn_action_set", "ts5", "ts4", "history", "network_similarity"),
    "lbf": ("lbf",),
}


def route(a, parser):
    requested = a.suite
    default = a.protocol in (DEFAULT_PROTOCOL, LEGACY_DEFAULT_PROTOCOL)
    generated = {"ts4": "ts4", "ts5-var-0.5m": "ts5_var_0p5m"}
    if a.task in generated:
        if requested != "smacv2" or not default:
            parser.error(f"use --suite smacv2 --task {a.task} without --protocol")
        a.protocol = f"configs/continual/task_transfer/{generated[a.task]}.json"
        a.family, a.suite = "smacv2", "smac_sequence"
        return
    if requested == "smac":
        if a.task:
            if not default:
                parser.error("choose --task or --protocol")
            suffix = ("_igapr" if a.method == "tkpr_cpr_simple_truncated_softplus"
                      else "_value_cloning" if a.method == "value_cloning" else "")
            a.protocol = f"configs/continual/smac_sequence/{a.task}{suffix}.json"
        if a.task or not default:
            a.suite = "smac_sequence"
    elif a.task:
        parser.error("--task marines/sz requires --suite smac")
    elif requested == "smacv2":
        try:
            spec = load_protocol(a.protocol)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        if not isinstance(spec, dict):
            parser.error("expected a JSON protocol object")
        key = spec.get("id", "")
        if spec.get("group") in ("ts4", "ts5_var"):
            a.task = "ts4" if spec["group"] == "ts4" else "ts5-var-0.5m"
            a.family, a.suite = "smacv2", "smac_sequence"
            return
        if "scenarios" in spec:
            a.suite = "continual"
        elif key.startswith("vdn_network_similarity"):
            a.suite = "network_similarity"
        elif key.startswith("vdn_task_history"):
            a.suite = "history"
        elif key == "ts5":
            a.suite = "ts5"
        elif key.startswith("szc_") and spec.get("suite") == "ts4":
            a.suite = "ts4"
        else:
            a.suite = "vdn_action_set"
        if a.suite in ("history", "network_similarity"):
            a.algorithm = a.algorithm or "vdn"
            a.method = a.method or "baseline"
        if a.suite in ("ts5", "ts4"):
            a.ts3_role = a.ts3_role or "full"
            a.algorithm = a.algorithm or spec.get("algorithm", "vdn")
            chi = a.suite == "ts4" or spec.get("intervention") == "single_ff_chi_comparison"
            a.method = a.method or ("softprotect_chi" if chi else "baseline")
    if a.architecture and a.suite != "smac_sequence":
        parser.error("--architecture is for Marines, SZ, TS4 or TS5-VAR-0.5M")
    # Old launch commands, scheduler plans and checkpoint evaluators retain
    # their original driver keys. Only family names are advertised.
    for family, drivers in FAMILIES.items():
        if a.suite in drivers:
            a.family = family
            return
    parser.error("choose --suite smac, smacv2 or lbf")

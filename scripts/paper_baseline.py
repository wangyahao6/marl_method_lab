"""Resolve one standalone paper baseline protocol. Never submit a run."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = {
    "ts5": "action_preference/ts5/vdn_value_cloning_0p5m.json",
    "lbf": "action_preference/lbf/lbf_2m.json",
    "ts4": "task_transfer/ts4.json",
    "ts5_var": "task_transfer/ts5_var_0p5m.json",
    "marines": "smac_sequence/marines.json",
    "sz": "smac_sequence/sz.json",
}
METHODS = ("ft", "er", "ewc", "agem", "gac", "value_cloning", "macpro")


def resolve(group, name):
    protocol = json.loads((ROOT / "configs/continual" / BASE[group]).read_text())
    for key in ("full_shared_prefix", "value_cloning", "reference_validation",
                "tkpr_cpr_simple_truncated_softplus", "topk_preference"):
        protocol.pop(key, None)
    protocol.update(id=f"{group}_paper_{name}", replay_on_switch="er" if name == "er" else "ft")
    if group not in ("ts5", "lbf"):
        protocol.update(architecture="pin", pin_minimal=True)
    if group == "ts5":
        protocol.update(save_final_replay=False)
    protocol.setdefault("final_evaluation", dict(seeds=[93101, 93102, 93103, 93104],
                                                 episodes_per_seed=32, task_seed_stride=100))
    if name == "value_cloning":
        protocol["value_cloning"] = {"weight": 1.0}
        protocol.setdefault("action_set", {}).update(episode_selection="td_top_return",
                                                    td_return_window=1000, batch_episodes_per_task=8)
    elif name not in ("ft", "er"):
        protocol["continual_method"] = {"name": name}
        if name == "agem":
            protocol["continual_method"].update(memory_episodes_per_task=100, sample_episodes_per_task=8)
    return protocol


def flags(group, name):
    suite = "smac" if group in ("marines", "sz") else "lbf" if group == "lbf" else "smacv2"
    algorithm = "qmix" if group in ("ts5", "lbf") else "qmix_macpro_attn"
    method = name if name == "value_cloning" else "baseline"
    return ["--suite", suite, "--algorithm", algorithm, "--method", method]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=BASE)
    parser.add_argument("name", choices=METHODS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as f:
        json.dump(resolve(args.group, args.name), f, indent=2)
        f.write("\n")
    print(*flags(args.group, args.name), "--protocol", args.output)

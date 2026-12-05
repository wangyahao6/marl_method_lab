"""Generate a named two-task alternating protocol for vdn_action_set."""
import argparse
import copy
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "configs/continual/action_preference/szc/szc_vdn64_rmsprop_shared_1m.json"


def positive_integer(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs=2, choices=("stalker", "zealot", "colossus"),
                        default=["stalker", "zealot"])
    parser.add_argument("--cycles", type=positive_integer, default=3,
                        help="number of A-B pairs")
    parser.add_argument("--stage-steps", type=positive_integer, default=1000000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.tasks[0] == args.tasks[1]:
        parser.error("choose two different tasks")

    protocol = copy.deepcopy(json.loads(TEMPLATE.read_text()))
    protocol["id"] = args.output.stem
    protocol["algorithm"] = "vdn_1ff"
    protocol["full_shared_prefix"] = True
    protocol["tasks"] = {task: protocol["tasks"][task] for task in args.tasks}
    protocol["stages"] = [
        {"task": task, "steps": args.stage_steps}
        for _ in range(args.cycles) for task in args.tasks
    ]
    deltas = protocol["action_set"]["delta_candidates_by_task"]
    protocol["action_set"]["delta_candidates_by_task"] = {
        task: deltas[task] for task in args.tasks
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        handle.write(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"protocol": str(args.output), "tasks": args.tasks,
                      "stages": len(protocol["stages"]),
                      "training_steps": 2 * args.cycles * args.stage_steps}))


if __name__ == "__main__":
    main()

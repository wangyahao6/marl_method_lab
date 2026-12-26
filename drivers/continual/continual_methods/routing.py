"""Shared MACPro hooks. Evaluation never uses the task label for CTDE routing."""
import copy

import torch as th

from common.evaluation import isolated_rollouts
from . import build


def is_macpro(method):
    return method is not None and method.name == "macpro"


def start(method, learner, task, phase, make_runner):
    if not is_macpro(method):
        return method.on_task_start(learner, task, phase)
    with isolated_rollouts():
        return method.on_task_start(learner, task, phase, probe_runner_fn=make_runner)


def observe(method, learner, batch, t_env, append, out):
    if is_macpro(method):
        stats = method.on_episode_end(learner, batch, t_env)
        if stats:
            append(out / "continual_method_updates.jsonl",
                   dict(stats, event="probing_update", t_env=t_env, task=method.current_original_task))


def route(method, state, task, make_runner):
    if not is_macpro(method):
        return None, {}
    with isolated_rollouts():
        return method.select_eval_heads(state, task, probe_runner_fn=make_runner)


def restore(protocol, args, checkpoint):
    config = protocol.get("continual_method") or {}
    if config.get("name") != "macpro":
        return None
    cpu = copy.copy(args)
    cpu.device, cpu.use_cuda = "cpu", False
    method = build(config, cpu, seed=args.seed)
    state = th.load(checkpoint / "continual_method.th", map_location="cpu")
    method.load_state_dict(state)
    return method

"""CPU rollout block shared by the roster and history evaluators."""
import copy
import logging
import random
from contextlib import contextmanager

import numpy as np
import torch as th


def fixed_seed_plan(task_index, focus, *, stride=100):
    base = 91101 if focus else 91001
    blocks = [base + stride * task_index + index for index in range(4 if focus else 2)]
    return blocks, 32 if focus else 16


def evaluate_block(args, spec, controller_scheme, agent_state, task, seed, count, *,
                   make_controller, make_runner, make_logger, record=None, include_return=False):
    ea = copy.deepcopy(args)
    ea.device = 'cpu'
    ea.use_cuda = False
    ea.env_args['seed'] = seed
    _, groups, _ = spec
    mac = make_controller(controller_scheme, groups, ea)
    mac.agent.load_state_dict(agent_state)
    mac.agent.eval()
    runner = make_runner(ea, make_logger(logging.getLogger('eval')))
    rows = []
    try:
        runner.env.set_task(task)
        runner.setup(*spec, mac)
        with th.no_grad():
            for index in range(count):
                runner.run(test_mode=True)
                row = dict(env_seed=seed, episode=index,
                           won=bool(runner.env.last_info.get('battle_won', False)), length=runner.t)
                if include_return:
                    row['return_value'] = float(runner.batch['reward'].sum())
                if record is not None:
                    record(row)
                rows.append(row)
    finally:
        runner.close_env()
    return rows


def record_seen_tasks(order, evaluate, *, exclude=None):
    """Record supplementary evaluations once per task without blocking training."""
    for task in dict.fromkeys(order):
        if task == exclude:
            continue
        try:
            evaluate(task)
        except Exception:
            logging.exception("Could not record supplementary evaluation for %s", task)


@contextmanager
def isolated_rollouts():
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with th.random.fork_rng(devices=[]):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def seed_blocks(settings, episodes=None):
    """Split an optional total in seed order, assigning the remainder first."""
    seeds = settings["seeds"]
    for index, seed in enumerate(seeds):
        if episodes is None:
            count = settings["episodes_per_seed"]
        else:
            remaining = len(seeds) - index
            count = (episodes + remaining - 1) // remaining
            episodes -= count
        if count:
            yield seed, count


def rollout_summary(task, rows):
    wins = sum(row["won"] for row in rows)
    return dict(task=task, wins=wins, episodes=len(rows), win_rate=wins / len(rows), outcomes=rows)


@contextmanager
def greedy_inference(agent, q_steps=None):
    """Capture raw Q before action masking. Never keep the hook across rollouts."""
    def capture(_agent, _inputs, output):
        q_steps.append(output[0].detach().to(dtype=th.float32))

    hook = agent.register_forward_hook(capture) if q_steps is not None else None
    try:
        with th.no_grad():
            yield
    finally:
        if hook is not None:
            hook.remove()

"""SMACv2 roster layout and greedy rollouts with fixed action slots."""
import copy
import logging
import random
from contextlib import contextmanager

import numpy as np
import torch as th
import train as base
from common.checkpoints import restore_eval_agent
from common.evaluation import greedy_inference


def augmented_scheme(spec):
    scheme, groups, preprocess = spec
    return base.ReplayBuffer(scheme, groups, 1, 2, preprocess=preprocess).scheme


def layout(runner):
    info = runner.get_env_info()
    raw = runner.env.wrapped.env
    return dict(obs_shape=info["obs_shape"], state_shape=info["state_shape"],
                n_agents=info["n_agents"], n_actions=info["n_actions"],
                n_enemies=raw.n_enemies, map_type=raw.map_type,
                attack_offset=raw.n_actions_no_attack, unit_type_bits=raw.unit_type_bits)


@contextmanager
def greedy_runner(args, spec, expected_layout, agent_state, task, seed, *, q_steps=None):
    ea = copy.deepcopy(args)
    ea.device, ea.use_cuda, ea.seed = "cpu", False, seed
    ea.env_args["seed"] = seed
    random.seed(seed)
    np.random.seed(seed)
    th.random.default_generator.manual_seed(seed)
    runner = base.EpisodeRunner(ea, base.Logger(logging.getLogger("action_set_eval")))
    try:
        actual = layout(runner)
        if actual != expected_layout:
            raise ValueError(f"shared Agent layout mismatch on {task}: {actual} vs {expected_layout}")
        scheme, groups, preprocess = spec
        mac = base.controllers[ea.mac](augmented_scheme(spec), groups, ea)
        restore_eval_agent(mac.agent, agent_state, freeze=True)
        runner.env.set_task(task)
        runner.setup(scheme, groups, preprocess, mac)
        with greedy_inference(mac.agent, q_steps):
            yield runner
    finally:
        runner.close_env()

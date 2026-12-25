"""Offline tests for the Online EWC / MAS / standard A-GEM baselines."""
import copy
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch as th

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "drivers/continual"))

from a2_local_gem import td_loss as agem_td_loss
from components.episode_buffer import EpisodeBatch
from continual_methods import build, validate_continual_method
from continual_methods.agem import agem_project
from continual_methods.episodes import batch_from_episodes, decision_length, pack_buffer_episodes
from continual_methods.importance import q_output_sensitivity
from memory.episodes import pack_episode

N_AGENTS, N_ACTIONS, OBS_DIM, STATE_DIM = 2, 3, 4, 2
GROUPS = {"agents": N_AGENTS}
SCHEME = {
    "obs": {"vshape": (OBS_DIM,), "group": "agents"},
    "state": {"vshape": (STATE_DIM,)},
    "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
    "actions_onehot": {"vshape": (N_ACTIONS,), "group": "agents"},
    "avail_actions": {"vshape": (N_ACTIONS,), "group": "agents", "dtype": th.int},
    "reward": {"vshape": (1,)},
    "terminated": {"vshape": (1,), "dtype": th.uint8},
    "filled": {"vshape": (1,), "dtype": th.long},
}


def tiny_scheme(n_agents=1, n_actions=1, obs_dim=1, state_dim=1):
    groups = {"agents": n_agents}
    scheme = {
        "obs": {"vshape": (obs_dim,), "group": "agents"},
        "state": {"vshape": (state_dim,)},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "actions_onehot": {"vshape": (n_actions,), "group": "agents"},
        "avail_actions": {"vshape": (n_actions,), "group": "agents", "dtype": th.int},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
        "filled": {"vshape": (1,), "dtype": th.long},
    }
    return scheme, groups


def packed_episode(length, seed=0, terminated_last=False, obs_value=None,
                   n_agents=N_AGENTS, n_actions=N_ACTIONS, obs_dim=OBS_DIM,
                   state_dim=STATE_DIM):
    """Packed episode matching the real EpisodeRunner convention.

    ``length`` is the number of executed actions (decision transitions); the
    data contains ``length + 1`` states and the runner marks *all* of them as
    filled, including the final bootstrap state written by last_data.
    """
    generator = th.Generator().manual_seed(seed)
    rows = length + 1
    actions = th.randint(0, n_actions, (rows, n_agents, 1), generator=generator)
    obs = th.rand(rows, n_agents, obs_dim, generator=generator)
    if obs_value is not None:
        obs = th.full((rows, n_agents, obs_dim), float(obs_value))
    reward = th.zeros(rows, 1)
    if length:
        reward[:length] = th.rand(length, 1, generator=generator)
    terminated = th.zeros(rows, 1, dtype=th.uint8)
    if terminated_last:
        terminated[length - 1] = 1
    filled = th.ones(rows, 1, dtype=th.long)  # runner marks the bootstrap row too
    return dict(length=length, seed=seed, data=dict(
        obs=obs,
        state=th.rand(rows, state_dim, generator=generator),
        actions=actions,
        actions_onehot=th.nn.functional.one_hot(actions.squeeze(-1), n_actions).float(),
        avail_actions=th.ones(rows, n_agents, n_actions, dtype=th.int),
        reward=reward,
        terminated=terminated,
        filled=filled,
    ))


def runner_batch(episodes, scheme, groups):
    """Build an EpisodeBatch exactly as the runner leaves it (bootstrap filled)."""
    steps = max(len(episode["data"]["filled"]) for episode in episodes)
    # EpisodeBatch reserves "filled" and adds it itself.
    alloc_scheme = {key: value for key, value in scheme.items() if key != "filled"}
    batch = EpisodeBatch(alloc_scheme, groups, len(episodes), steps)
    for index, episode in enumerate(episodes):
        rows = len(episode["data"]["filled"])
        for key, value in episode["data"].items():
            batch.data.transition_data[key][index, :rows] = value
        for key, value in episode["data"].items():
            if rows < steps:
                batch.data.transition_data[key][index, rows:] = 0
        # The real runner sets filled=1 on rows 0..T (including bootstrap).
        batch.data.transition_data["filled"][index, :rows, 0] = episode["data"]["filled"].view(-1)
    return batch


class FakeFTBuffer:
    """Minimal FT buffer interface used by pack_buffer_episodes."""

    def __init__(self, batch):
        self.batch = batch
        self.mode = "ft"
        self.episodes_in_buffer = batch.batch_size

    def __getitem__(self, item):
        return self.batch[item]


def build_method(name, learner, scheme=SCHEME, groups=GROUPS, **overrides):
    config = {"name": name, **overrides}
    return build(config, learner.args, scheme=scheme, groups=groups, seed=11)


class ToyAgent(th.nn.Module):
    def __init__(self, obs_dim=OBS_DIM, n_agents=N_AGENTS, n_actions=N_ACTIONS):
        super().__init__()
        self.n_agents = n_agents
        self.net = th.nn.Sequential(th.nn.Linear(obs_dim * n_agents, 8), th.nn.Tanh(),
                                    th.nn.Linear(8, n_agents * n_actions))

    def forward(self, inputs):
        return self.net(inputs)


class ToyMAC:
    def __init__(self, agent):
        self.agent = agent
        self.hidden_states = None

    def init_hidden(self, batch_size):
        self.hidden_states = th.zeros(batch_size, 1)

    def forward(self, batch, t):
        obs = batch["obs"][:, t]
        output = self.agent(obs.reshape(obs.shape[0], -1))
        n_agents = output.shape[-1] // 1
        return output.view(obs.shape[0], obs.shape[1], -1)


class ToyLearner:
    def __init__(self, obs_dim=OBS_DIM, n_agents=N_AGENTS, n_actions=N_ACTIONS):
        self.mac = ToyMAC(ToyAgent(obs_dim, n_agents, n_actions))
        self.target_mac = ToyMAC(ToyAgent(obs_dim, n_agents, n_actions))
        self.args = SimpleNamespace(device="cpu", gamma=0.99, double_q=True, n_agents=n_agents)


class OppositeGradientAgent(th.nn.Module):
    """q = w * tanh(x) + b with a bias tuned so the sign of q flips with x."""

    def __init__(self):
        super().__init__()
        self.w = th.nn.Parameter(th.tensor(1.0))
        self.b = th.nn.Parameter(th.tensor(-0.5))

    def forward(self, inputs):
        hidden = th.tanh(inputs)
        return self.w * hidden + self.b


class OppositeGradientMAC:
    def __init__(self):
        self.agent = OppositeGradientAgent()
        self.hidden_states = None

    def init_hidden(self, batch_size):
        self.hidden_states = th.zeros(batch_size, 1)

    def forward(self, batch, t):
        obs = batch["obs"][:, t]  # [B, 1, 1]
        output = self.agent(obs.reshape(obs.shape[0], -1))  # [B]
        return output.view(obs.shape[0], 1, 1)


def opposite_gradient_learner():
    learner = SimpleNamespace(mac=OppositeGradientMAC(),
                              args=SimpleNamespace(device="cpu", gamma=0.99,
                                                   double_q=True, n_agents=1))
    learner.target_mac = OppositeGradientMAC()
    return learner


class ConfigValidationTest(unittest.TestCase):
    def test_defaults_and_unknown_keys(self):
        self.assertEqual(validate_continual_method({"name": "ewc"})["coef"], 10000.0)
        self.assertEqual(validate_continual_method({"name": "mas"})["normalize_task"], True)
        self.assertEqual(validate_continual_method({"name": "agem"})["memory_episodes_per_task"], 100)
        self.assertEqual(validate_continual_method({"name": "agem"})["sample_episodes_per_task"], 8)
        with self.assertRaises(ValueError):
            validate_continual_method({"name": "ewc", "not_a_setting": 1})
        with self.assertRaises(ValueError):
            validate_continual_method({"name": "swa"})
        with self.assertRaises(ValueError):
            validate_continual_method({"name": "ewc", "importance_decay": 1.0})
        with self.assertRaises(ValueError):
            validate_continual_method({"name": "agem", "memory_episodes_per_task": 2,
                                       "sample_episodes_per_task": 4})
        with self.assertRaises(ValueError):
            validate_continual_method({"name": "ewc", "normalize_task": True})


class EpisodeSemanticsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        th.set_num_threads(1)

    def test_decision_length_drops_runner_bootstrap_row(self):
        episode = packed_episode(3, seed=1)
        self.assertEqual(int(episode["data"]["filled"].sum().item()), 4)
        self.assertEqual(decision_length(episode["data"]["filled"].view(-1)), 3)

    def test_packing_keeps_t_plus_one_states_and_rebuild_clears_bootstrap_filled(self):
        episodes = [packed_episode(4, seed=1), packed_episode(2, seed=2)]
        buffer = FakeFTBuffer(runner_batch(episodes, SCHEME, GROUPS))
        packed = pack_buffer_episodes(buffer, count=2, rng=np.random.default_rng(0))
        self.assertEqual(sorted(episode["length"] for episode in packed), [2, 4])
        self.assertEqual([len(episode["data"]["obs"]) for episode in packed], [5, 3])
        self.assertEqual([int(episode["data"]["filled"].sum().item()) for episode in packed],
                         [5, 3])
        batch = batch_from_episodes(packed, SCHEME, GROUPS, "cpu")
        self.assertEqual(batch.max_seq_length, 5)
        self.assertEqual(batch.episode_decision_lengths, [4, 2])
        self.assertEqual([int(batch["filled"][index].sum().item()) for index in range(2)], [4, 2])
        # The bootstrap row remains in obs/state/avail_actions for the TD target.
        for index, episode in enumerate(packed):
            length = episode["length"]
            self.assertTrue(th.equal(batch["obs"][index, length],
                                     episode["data"]["obs"][length]))
            self.assertTrue(th.equal(batch["avail_actions"][index, length],
                                     episode["data"]["avail_actions"][length]))
            self.assertEqual(int(batch["filled"][index, length].item()), 0)

    def test_mixed_length_decision_mask_counts_real_transitions(self):
        episodes = [packed_episode(4, seed=1), packed_episode(2, seed=2),
                    packed_episode(1, seed=3)]
        batch = batch_from_episodes(episodes, SCHEME, GROUPS, "cpu")
        # QLearner.train uses filled[:, :-1] after inserting the bootstrap row.
        mask = batch["filled"][:, :-1].float()
        self.assertEqual([int(mask[index].sum().item()) for index in range(3)], [4, 2, 1])

    def test_episode_limit_truncation_keeps_bootstrap_target(self):
        learner = ToyLearner()
        episodes = [packed_episode(4, seed=1), packed_episode(4, seed=2)]
        batch = batch_from_episodes(episodes, SCHEME, GROUPS, "cpu")
        self.assertEqual([int(batch["filled"][index].sum().item()) for index in range(2)],
                         [4, 4])
        loss = agem_td_loss(learner.mac, learner.target_mac, batch, learner.args)
        self.assertTrue(th.isfinite(loss))
        self.assertEqual(int(batch["filled"][:, :-1].sum().item()), 8)

    def test_agem_td_loss_does_not_count_bootstrap_rows(self):
        th.manual_seed(4)
        learner = ToyLearner()
        episodes = [packed_episode(3, seed=5), packed_episode(1, seed=6)]
        batch = batch_from_episodes(episodes, SCHEME, GROUPS, "cpu")
        combined = float(agem_td_loss(learner.mac, learner.target_mac, batch,
                                      learner.args).item())
        separate = []
        for episode in episodes:
            single = batch_from_episodes([episode], SCHEME, GROUPS, "cpu")
            separate.append(float(agem_td_loss(learner.mac, learner.target_mac, single,
                                               learner.args).item()))
        expected = (separate[0] * 3 + separate[1] * 1) / 4.0
        self.assertAlmostEqual(combined, expected, places=5)

    def test_importance_ignores_bootstrap_state(self):
        learner = ToyLearner()
        base = packed_episode(3, seed=7)
        modified = copy.deepcopy(base)
        modified["data"]["obs"][-1] = 999.0
        modified["data"]["state"][-1] = -999.0
        modified["data"]["avail_actions"][-1] = 0
        first = q_output_sensitivity(learner, [base], SCHEME, GROUPS, device="cpu",
                                     episodes_limit=1, steps_limit=101, stride=1)
        second = q_output_sensitivity(learner, [modified], SCHEME, GROUPS, device="cpu",
                                      episodes_limit=1, steps_limit=101, stride=1)
        for key in first:
            self.assertTrue(th.equal(first[key], second[key]),
                            "bootstrap state must not contribute to importance")


def batch_average_importance(learner, episodes, scheme, groups, *, steps_limit, stride):
    """Previous (buggy) implementation kept for the regression comparison."""
    batch = batch_from_episodes(episodes, scheme, groups, "cpu")
    parameters = [(name, parameter) for name, parameter in learner.mac.agent.named_parameters()
                  if parameter.requires_grad]
    values = [parameter for _, parameter in parameters]
    names = [name for name, _ in parameters]
    lengths = [min(int(episode["length"]), steps_limit) for episode in episodes]
    forward_steps = max(lengths)
    accumulated = {name: th.zeros_like(parameter) for name, parameter in parameters}
    learner.mac.init_hidden(batch.batch_size)
    q_values = [learner.mac.forward(batch, t=t) for t in range(forward_steps)]
    filled = batch["filled"][:, :forward_steps].float()
    for t in range(forward_steps):
        if t % stride:
            continue
        valid = filled[:, t].squeeze(-1)
        if float(valid.sum().item()) == 0:
            continue
        q = q_values[t]
        per_episode = 0.5 * (q * q).sum(dim=(1, 2)) / q.shape[1]
        loss = (per_episode * valid).sum() / valid.sum().clamp_min(1.0)
        gradients = th.autograd.grad(loss, values, retain_graph=True, allow_unused=True)
        for name, gradient in zip(names, gradients):
            if gradient is not None:
                accumulated[name] += gradient.detach() ** 2
    denominator = float(max(sum(lengths), 1))
    return {name: value / denominator for name, value in accumulated.items()}


class ImportanceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        th.set_num_threads(1)

    def test_q_sensitivity_is_positive_squared_gradient_and_normalizes(self):
        learner = ToyLearner()
        episodes = [packed_episode(3, seed=1), packed_episode(2, seed=2)]
        importance = q_output_sensitivity(learner, episodes, SCHEME, GROUPS, device="cpu",
                                          episodes_limit=2, steps_limit=3, stride=1)
        self.assertTrue(importance)
        for value in importance.values():
            self.assertGreaterEqual(float(value.min().item()), 0.0)
        normalized = q_output_sensitivity(learner, episodes, SCHEME, GROUPS, device="cpu",
                                          episodes_limit=2, steps_limit=3, stride=1,
                                          normalize=True)
        total = sum(float(value.abs().sum().item()) for value in normalized.values())
        count = sum(value.numel() for value in normalized.values())
        self.assertAlmostEqual(total / count, 1.0, places=4)

    def test_stride_changes_accumulation_but_keeps_valid_steps_only(self):
        learner = ToyLearner()
        episodes = [packed_episode(3, seed=3)]
        dense = q_output_sensitivity(learner, episodes, SCHEME, GROUPS, device="cpu",
                                     episodes_limit=1, steps_limit=3, stride=1)
        sparse = q_output_sensitivity(learner, episodes, SCHEME, GROUPS, device="cpu",
                                      episodes_limit=1, steps_limit=3, stride=2)
        dense_total = sum(float(value.sum().item()) for value in dense.values())
        sparse_total = sum(float(value.sum().item()) for value in sparse.values())
        self.assertGreater(dense_total, 0.0)
        self.assertGreater(sparse_total, 0.0)
        self.assertNotAlmostEqual(dense_total, sparse_total, places=6)

    def test_steps_limit_caps_decision_indices_at_zero_to_limit_minus_one(self):
        learner = ToyLearner()
        episode = packed_episode(5, seed=8)
        capped = q_output_sensitivity(learner, [episode], SCHEME, GROUPS, device="cpu",
                                      episodes_limit=1, steps_limit=3, stride=1)
        full = q_output_sensitivity(learner, [episode], SCHEME, GROUPS, device="cpu",
                                    episodes_limit=1, steps_limit=101, stride=1)
        capped_total = sum(float(value.sum().item()) for value in capped.values())
        full_total = sum(float(value.sum().item()) for value in full.values())
        self.assertGreater(capped_total, 0.0)
        self.assertGreater(full_total, 0.0)
        self.assertNotAlmostEqual(capped_total, full_total, places=6)

    def test_per_episode_square_accumulation_matches_reference_and_differs_from_average(self):
        scheme, groups = tiny_scheme()
        learner = opposite_gradient_learner()
        # Same single-decision structure, observations on opposite sides of the
        # quadratic Q surface so the per-episode gradients point in opposite
        # directions (verified explicitly below).
        episodes = [packed_episode(1, seed=1, obs_value=0.5, n_agents=1, n_actions=1,
                                   obs_dim=1, state_dim=1),
                    packed_episode(1, seed=2, obs_value=3.0, n_agents=1, n_actions=1,
                                   obs_dim=1, state_dim=1)]
        batch = batch_from_episodes(episodes, scheme, groups, "cpu")
        learner.mac.init_hidden(2)
        q = learner.mac.forward(batch, t=0)
        gradients = []
        for index in range(2):
            loss = 0.5 * (q[index] * q[index]).sum()
            gradients.append(th.autograd.grad(loss, list(learner.mac.agent.parameters()),
                                             retain_graph=True, allow_unused=True))
        dot = sum(float((first * second).sum().item())
                  for first, second in zip(gradients[0], gradients[1]))
        self.assertLess(dot, 0.0, "test setup must produce opposing episode gradients")

        new = q_output_sensitivity(learner, episodes, scheme, groups, device="cpu",
                                   episodes_limit=2, steps_limit=1, stride=1)
        old = batch_average_importance(learner, episodes, scheme, groups,
                                       steps_limit=1, stride=1)
        self.assertFalse(all(th.allclose(new[key], old[key]) for key in new),
                         "per-episode squared accumulation must differ from batch averaging")
        for key in new:
            self.assertGreaterEqual(float(new[key].abs().sum().item()),
                                    float(old[key].abs().sum().item()) - 1e-9)

        # Independent reference: run the estimator on one episode at a time,
        # undo its per-episode denominator, then renormalize by the total number
        # of decision steps actually sampled.
        reference = None
        denominator = 0
        for episode in episodes:
            single = q_output_sensitivity(learner, [episode], scheme, groups, device="cpu",
                                          episodes_limit=1, steps_limit=1, stride=1)
            weight = min(int(episode["length"]), 1)
            denominator += weight
            scaled = {key: value * weight for key, value in single.items()}
            reference = scaled if reference is None else {
                key: reference[key] + scaled[key] for key in reference}
        reference = {key: value / denominator for key, value in reference.items()}
        for key in new:
            self.assertTrue(th.allclose(new[key], reference[key], atol=1e-8),
                            f"per-episode reference mismatch for {key}")

    def test_denominator_is_actual_sampled_decision_steps(self):
        learner = ToyLearner()
        # A constant observation makes every decision timestep give the same
        # gradient.  The estimate must then be identical for episodes of
        # different lengths, because numerator and denominator both use the
        # actual number of decision steps.
        short = [packed_episode(2, seed=9, obs_value=0.7)]
        long = [packed_episode(5, seed=9, obs_value=0.7)]
        short_importance = q_output_sensitivity(learner, short, SCHEME, GROUPS, device="cpu",
                                                episodes_limit=1, steps_limit=101, stride=1)
        long_importance = q_output_sensitivity(learner, long, SCHEME, GROUPS, device="cpu",
                                               episodes_limit=1, steps_limit=101, stride=1)
        for key in short_importance:
            self.assertTrue(th.allclose(short_importance[key], long_importance[key], atol=1e-8),
                            "denominator must use the actual decision-step count")



    def test_default_configuration_uses_105_autograd_calls(self):
        learner = ToyLearner()
        episodes = [packed_episode(101, seed=100 + index) for index in range(5)]
        with patch.object(th.autograd, "grad", wraps=th.autograd.grad) as counted:
            q_output_sensitivity(learner, episodes, SCHEME, GROUPS, device="cpu")
        # 5 episodes x ceil(101 / 5) strided decision steps (0,5,...,100) = 105.
        self.assertEqual(counted.call_count, 105)

    def test_gradient_call_count_respects_stride_and_episode_lengths(self):
        learner = ToyLearner()
        episodes = [packed_episode(3, seed=1), packed_episode(7, seed=2),
                    packed_episode(12, seed=3)]
        with patch.object(th.autograd, "grad", wraps=th.autograd.grad) as counted:
            q_output_sensitivity(learner, episodes, SCHEME, GROUPS, device="cpu",
                                 episodes_limit=3, steps_limit=101, stride=3)
        # T=3 -> t=0; T=7 -> 0,3,6; T=12 -> 0,3,6,9 => 8 calls.
        self.assertEqual(counted.call_count, 8)
        with patch.object(th.autograd, "grad", wraps=th.autograd.grad) as counted:
            q_output_sensitivity(learner, episodes, SCHEME, GROUPS, device="cpu",
                                 episodes_limit=3, steps_limit=10, stride=5)
        # Capped at decisions 0..9; t=0,5 only: T=3 -> 1, T=7 -> 2, T=12 -> 2.
        self.assertEqual(counted.call_count, 5)

    def test_single_step_q_squared_loss_matches_manual_importance(self):
        learner = ToyLearner()
        episode = packed_episode(1, seed=21)
        batch = batch_from_episodes([episode], SCHEME, GROUPS, "cpu")
        learner.mac.init_hidden(1)
        q = learner.mac.forward(batch, t=0)
        loss = 0.5 * (q * q).sum() / q.shape[1]
        parameters = [parameter for _, parameter in
                      [(name, parameter) for name, parameter in
                       learner.mac.agent.named_parameters() if parameter.requires_grad]]
        gradients = th.autograd.grad(loss, parameters)
        expected = {name: gradient.detach() ** 2
                    for (name, _), gradient in zip(
                        [(name, parameter) for name, parameter in
                         learner.mac.agent.named_parameters()
                         if parameter.requires_grad], gradients)}
        got = q_output_sensitivity(learner, [episode], SCHEME, GROUPS, device="cpu",
                                   episodes_limit=1, steps_limit=1, stride=1)
        for name in expected:
            self.assertTrue(th.allclose(expected[name], got[name], atol=1e-10), name)

    def test_denominator_equals_episodes_times_steps_when_all_cover_horizon(self):
        learner = ToyLearner()
        episodes = [packed_episode(6, seed=31), packed_episode(8, seed=32)]
        got = q_output_sensitivity(learner, episodes, SCHEME, GROUPS, device="cpu",
                                   episodes_limit=2, steps_limit=5, stride=1)
        reference, denominator = None, 0
        for episode in episodes:
            single = q_output_sensitivity(learner, [episode], SCHEME, GROUPS,
                                          device="cpu", episodes_limit=1,
                                          steps_limit=5, stride=1)
            weight = min(int(episode["length"]), 5)
            denominator += weight
            scaled = {key: value * weight for key, value in single.items()}
            reference = scaled if reference is None else {
                key: reference[key] + scaled[key] for key in reference}
        self.assertEqual(denominator, 10)  # equals episodes_limit * steps_limit here
        for name in got:
            self.assertTrue(th.allclose(got[name], reference[name] / denominator, atol=1e-9))

class RegularizationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        th.set_num_threads(1)

    def test_ewc_first_task_has_no_penalty_then_online_average(self):
        learner = ToyLearner()
        method = build_method("ewc", learner, importance_episodes=2)
        self.assertIsNone(method.regularization_loss(learner))
        raw = {name: th.full_like(parameter, 2.0)
               for name, parameter in method.agent_parameters(learner)}
        method.update_state(learner, raw)
        self.assertEqual(method.tasks_seen, 1)
        # Online EWC starts from a zero importance state: (1 - decay) * F_new.
        for name in method.importance:
            expected = (1.0 - 0.9) * 2.0
            self.assertAlmostEqual(float(method.importance[name].mean().item()), expected, places=5)
        loss = method.regularization_loss(learner)
        self.assertIsNotNone(loss)
        self.assertEqual(float(loss.detach().item()), 0.0)

    def test_ewc_penalty_pulls_parameters_towards_anchor(self):
        learner = ToyLearner()
        method = build_method("ewc", learner, importance_episodes=2)
        raw = {name: th.ones_like(parameter)
               for name, parameter in method.agent_parameters(learner)}
        method.update_state(learner, raw)
        with th.no_grad():
            for parameter in learner.mac.agent.parameters():
                parameter.add_(0.05)
        before = method.anchor_offset(learner)
        loss = method.regularization_loss(learner)
        self.assertGreater(float(loss.detach().item()), 0.0)
        loss.backward()
        with th.no_grad():
            for parameter in learner.mac.agent.parameters():
                parameter.add_(-0.01 * parameter.grad)
        after = method.anchor_offset(learner)
        self.assertLess(after, before)

    def test_mas_normalizes_new_task_importance_before_ema(self):
        learner = ToyLearner()
        method = build_method("mas", learner, importance_episodes=2)
        raw = {name: th.full_like(parameter, 2.0)
               for name, parameter in method.agent_parameters(learner)}
        normalized, scale = method._normalize_task(raw)
        self.assertAlmostEqual(scale, 2.0, places=5)
        total = sum(float(value.abs().sum().item()) for value in normalized.values())
        count = sum(value.numel() for value in normalized.values())
        self.assertAlmostEqual(total / count, 1.0, places=5)
        method.update_state(learner, raw)
        for name in method.importance:
            self.assertAlmostEqual(float(method.importance[name].mean().item()),
                                   (1.0 - 0.9) * 1.0, places=5)
        self.assertEqual(method.last_task_summary.get("normalize_task", True), True)

    def test_ewc_and_mas_do_not_share_the_same_state_update(self):
        learner = ToyLearner()
        ewc = build_method("ewc", learner, importance_episodes=2)
        mas = build_method("mas", learner, importance_episodes=2)
        raw = {name: th.full_like(parameter, 2.0)
               for name, parameter in ewc.agent_parameters(learner)}
        ewc.update_state(learner, raw)
        mas.update_state(learner, raw)
        ewc_mean = np.mean([float(value.mean().item()) for value in ewc.importance.values()])
        mas_mean = np.mean([float(value.mean().item()) for value in mas.importance.values()])
        self.assertAlmostEqual(ewc_mean, 0.2, places=5)
        self.assertAlmostEqual(mas_mean, 0.1, places=5)

    def test_parameter_set_mismatch_is_rejected(self):
        learner = ToyLearner()
        method = build_method("ewc", learner, importance_episodes=2)
        raw = {name: th.ones_like(parameter)
               for name, parameter in method.agent_parameters(learner)}
        method.update_state(learner, raw)
        victim = next(iter(method.importance))
        method.importance.pop(victim)
        with self.assertRaises(ValueError):
            method.update_state(learner, raw)

    def test_regularization_loss_rejects_restored_state_mismatch(self):
        learner = ToyLearner()
        for mutation in ("extra", "missing", "anchor_shape", "importance_shape"):
            method = build_method("ewc", learner, importance_episodes=2)
            raw = {name: th.ones_like(parameter)
                   for name, parameter in method.agent_parameters(learner)}
            method.update_state(learner, raw)
            state = method.state_dict()
            victim = next(iter(state["anchor"]))
            if mutation == "extra":
                bogus = th.zeros_like(state["anchor"][victim])
                state["anchor"]["bogus"] = bogus
                state["importance"]["bogus"] = bogus.clone()
            elif mutation == "missing":
                state["anchor"].pop(victim)
                state["importance"].pop(victim)
            elif mutation == "anchor_shape":
                state["anchor"][victim] = th.zeros(1)
            else:
                state["importance"][victim] = th.zeros(1)
            restored = build_method("ewc", learner, importance_episodes=2)
            restored.load_state_dict(state)  # key sets still agree with each other
            with self.assertRaises(ValueError, msg=mutation):
                restored.regularization_loss(learner)

    def test_regularized_state_roundtrip(self):
        for name in ("ewc", "mas"):
            learner = ToyLearner()
            method = build_method(name, learner, importance_episodes=2)
            raw = {parameter_name: th.full_like(parameter, 1.5)
                   for parameter_name, parameter in method.agent_parameters(learner)}
            method.update_state(learner, raw)
            state = method.state_dict()
            restored = build_method(name, learner, importance_episodes=2)
            restored.load_state_dict(state)
            self.assertEqual(restored.tasks_seen, 1)
            for key in method.anchor:
                self.assertTrue(th.equal(method.anchor[key], restored.anchor[key]))
                self.assertTrue(th.equal(method.importance[key], restored.importance[key]))
            with self.assertRaises(ValueError):
                build_method(name, learner, importance_episodes=3).load_state_dict(state)


class AGEMProjectionTest(unittest.TestCase):
    def test_no_conflict_keeps_gradient(self):
        current = [th.tensor([1.0, 2.0]), th.tensor([-1.0, 0.5])]
        reference = [th.tensor([2.0, 0.0]), th.tensor([0.0, 1.0])]
        projected, stats = agem_project(current, reference)
        self.assertEqual(stats["agem_conflict"], 0.0)
        self.assertEqual(stats["agem_projected"], 0.0)
        for before, after in zip(current, projected):
            self.assertTrue(th.equal(before, after))
        self.assertGreater(stats["agem_dot"], 0.0)

    def test_conflict_projects_onto_half_space(self):
        current = [th.tensor([-3.0, 1.0]), th.tensor([2.0, -2.0])]
        reference = [th.tensor([1.0, 1.0]), th.tensor([0.5, 0.0])]
        projected, stats = agem_project(current, reference)
        self.assertEqual(stats["agem_conflict"], 1.0)
        self.assertEqual(stats["agem_projected"], 1.0)
        dot_after = sum(float((a * b).sum().item()) for a, b in zip(projected, reference))
        self.assertGreaterEqual(dot_after, -1e-6)
        self.assertNotAlmostEqual(stats["agem_grad_norm_before"],
                                  stats["agem_grad_norm_after"], places=4)

    def test_zero_reference_stays_finite(self):
        current = [th.tensor([1.0, -1.0])]
        reference = [th.zeros(2)]
        projected, stats = agem_project(current, reference)
        self.assertTrue(all(th.isfinite(value).all() for value in projected))


class AGEMStateTest(unittest.TestCase):
    def test_memory_distribution_and_roundtrip(self):
        learner = ToyLearner()
        method = build_method("agem", learner, memory_episodes_per_task=3,
                              sample_episodes_per_task=2)
        method.memory = {"A": [packed_episode(2, seed=1), packed_episode(3, seed=2)],
                         "B": [packed_episode(1, seed=3)]}
        method.tasks_seen = 2
        sampled_by_task, counts = method._sample()
        self.assertEqual(counts, {"A": 2, "B": 2})
        self.assertEqual(sorted(sampled_by_task), ["A", "B"])
        self.assertEqual(len(sampled_by_task["A"]), 2)
        self.assertEqual(len(sampled_by_task["B"]), 2)
        self.assertEqual(sum(len(value) for value in sampled_by_task.values()), 4)
        state = method.state_dict()
        restored = build_method("agem", learner, memory_episodes_per_task=3,
                                sample_episodes_per_task=2)
        restored.load_state_dict(state)
        self.assertEqual(sorted(restored.memory), ["A", "B"])
        self.assertEqual(restored.tasks_seen, 2)
        self.assertTrue(th.equal(restored.memory["A"][0]["data"]["obs"],
                                 method.memory["A"][0]["data"]["obs"]))
        with self.assertRaises(ValueError):
            build_method("agem", learner, memory_episodes_per_task=4,
                         sample_episodes_per_task=2).load_state_dict(state)

    def test_corrupt_memory_length_is_rejected_on_load(self):
        learner = ToyLearner()
        method = build_method("agem", learner, memory_episodes_per_task=2,
                              sample_episodes_per_task=1)
        method.memory = {"A": [packed_episode(2, seed=1)]}
        state = method.state_dict()
        state["memory"]["A"][0]["length"] = 99
        restored = build_method("agem", learner, memory_episodes_per_task=2,
                                sample_episodes_per_task=1)
        with self.assertRaises(ValueError):
            restored.load_state_dict(state)

    def test_memory_rng_state_roundtrip_keeps_sample_sequence(self):
        learner = ToyLearner()
        method = build_method("agem", learner, memory_episodes_per_task=8,
                              sample_episodes_per_task=2)
        method.memory = {"A": [packed_episode(2, seed=index) for index in range(6)],
                         "B": [packed_episode(2, seed=100 + index) for index in range(6)]}
        state = method.state_dict()

        def sample_sequence(target):
            sequence = []
            for _ in range(3):
                sampled_by_task, counts = target._sample()
                sequence.append({task: [episode["seed"] for episode in episodes]
                                 for task, episodes in sampled_by_task.items()})
            return sequence

        expected = sample_sequence(method)
        restored = build_method("agem", learner, memory_episodes_per_task=8,
                                sample_episodes_per_task=2)
        restored.load_state_dict(state)
        self.assertEqual(restored.memory_rng.bit_generator.state,
                         state["memory_rng_state"])
        self.assertEqual(sample_sequence(restored), expected)

    def test_after_backward_projects_parameter_gradients(self):
        th.manual_seed(0)
        learner = ToyLearner()
        method = build_method("agem", learner, memory_episodes_per_task=4,
                              sample_episodes_per_task=1)
        method.memory = {"A": [packed_episode(2, seed=1)]}
        reference, counts, sampled = method.reference_gradient(learner)
        self.assertEqual(counts, {"A": 1})
        self.assertEqual(sampled, 1)
        parameters = [parameter for _, parameter in method.agent_parameters(learner)]
        # Force a conflict: the current gradient points against the memory gradient.
        for parameter, gradient in zip(parameters, reference):
            parameter.grad = -gradient.clone()
        stats = method.after_backward(learner)
        self.assertEqual(stats["agem_conflict"], 1.0)
        self.assertEqual(stats["agem_projected"], 1.0)
        self.assertEqual(stats["agem_memory_tasks"], 1)
        dot = sum(float((parameter.grad * gradient).sum().item())
                  for parameter, gradient in zip(parameters, reference))
        self.assertGreaterEqual(dot, -1e-6)
        self.assertEqual(method.projections, 1)

    def test_after_backward_keeps_gradient_without_conflict(self):
        th.manual_seed(0)
        learner = ToyLearner()
        method = build_method("agem", learner, memory_episodes_per_task=4,
                              sample_episodes_per_task=1)
        method.memory = {"A": [packed_episode(2, seed=1)]}
        reference, _, _ = method.reference_gradient(learner)
        parameters = [parameter for _, parameter in method.agent_parameters(learner)]
        for parameter, gradient in zip(parameters, reference):
            parameter.grad = gradient.clone()
        before = [parameter.grad.clone() for parameter in parameters]
        stats = method.after_backward(learner)
        self.assertEqual(stats["agem_conflict"], 0.0)
        for parameter, original in zip(parameters, before):
            self.assertTrue(th.equal(parameter.grad, original))



class AGEMNumericsTest(unittest.TestCase):
    def test_normal_conflict_is_projected_and_satisfies_constraint(self):
        current = [th.tensor([-3.0, 1.0]), th.tensor([2.0, -2.0])]
        reference = [th.tensor([1.0, 1.0]), th.tensor([0.5, 0.0])]
        projected, stats = agem_project(current, reference)
        self.assertEqual(stats["agem_conflict"], 1.0)
        self.assertEqual(stats["agem_projected"], 1.0)
        self.assertEqual(stats["agem_fallback"], 0.0)
        self.assertGreaterEqual(stats["agem_projection_residual"], -1e-5)

    def test_no_conflict_leaves_gradient_unchanged(self):
        current = [th.tensor([1.0, 2.0]), th.tensor([-1.0, 0.5])]
        reference = [th.tensor([2.0, 0.0]), th.tensor([0.0, 1.0])]
        projected, stats = agem_project(current, reference)
        self.assertEqual(stats["agem_conflict"], 0.0)
        self.assertEqual(stats["agem_projected"], 0.0)
        for before, after in zip(current, projected):
            self.assertTrue(th.equal(before, after))

    def test_zero_reference_is_reported_without_fake_projection(self):
        current = [th.tensor([1.0, -1.0])]
        reference = [th.zeros(2)]
        projected, stats = agem_project(current, reference)
        self.assertEqual(stats["agem_zero_reference"], 1.0)
        self.assertEqual(stats["agem_conflict"], 0.0)  # dot is zero, not negative
        self.assertEqual(stats["agem_projected"], 0.0)
        self.assertTrue(th.isfinite(projected[0]).all())

    def test_tiny_but_nonzero_reference_is_still_projected(self):
        current = [th.tensor([1.0, 0.0])]
        reference = [th.tensor([-1e-25, 0.0])]
        projected, stats = agem_project(current, reference)
        self.assertEqual(stats["agem_conflict"], 1.0)
        self.assertEqual(stats["agem_zero_reference"], 0.0)
        self.assertEqual(stats["agem_projected"], 1.0)
        self.assertTrue(th.isfinite(projected[0]).all())
        self.assertGreaterEqual(stats["agem_projection_residual"], -1e-5)

    def test_extreme_finite_gradients_stay_finite(self):
        current = [th.tensor([1e20, -1e20])]
        reference = [th.tensor([-1e20, 1e20])]
        projected, stats = agem_project(current, reference)
        self.assertTrue(th.isfinite(projected[0]).all())
        self.assertEqual(stats["agem_conflict"], 1.0)
        self.assertIn(stats["agem_projected"], (0.0, 1.0))

    def test_structure_mismatch_raises(self):
        with self.assertRaises(ValueError):
            agem_project([th.zeros(2)], [th.zeros(2), th.zeros(2)])
        with self.assertRaises(ValueError):
            agem_project([th.zeros(2)], [th.zeros(3)])
        with self.assertRaises(ValueError):
            agem_project([], [])
        with self.assertRaises(ValueError):
            agem_project([th.zeros(2)], ["not-a-tensor"])
        with self.assertRaises(ValueError):
            agem_project(["not-a-tensor"], [th.zeros(2)])

    def test_non_finite_inputs_raise(self):
        with self.assertRaises(ValueError):
            agem_project([th.tensor([float("nan")])], [th.ones(1)])
        with self.assertRaises(ValueError):
            agem_project([th.ones(1)], [th.tensor([float("inf")])])


class AGEMTaskGradientTest(unittest.TestCase):
    """The memory gradient must weight historical tasks equally, not by length."""

    def _task_gradient(self, learner, method, episodes):
        parameters = [parameter for _, parameter in method.agent_parameters(learner)]
        batch = batch_from_episodes(episodes, SCHEME, GROUPS, "cpu")
        loss = agem_td_loss(learner.mac, learner.target_mac, batch, learner.args)
        gradients = th.autograd.grad(loss, parameters, allow_unused=True)
        return [gradient.detach() if gradient is not None else th.zeros_like(parameter)
                for gradient, parameter in zip(gradients, parameters)]

    def test_unequal_task_lengths_use_equal_task_weight(self):
        th.manual_seed(7)
        learner = ToyLearner()
        long_episodes = [packed_episode(8, seed=100 + index) for index in range(4)]
        short_episodes = [packed_episode(2, seed=200 + index) for index in range(4)]
        method = build_method("agem", learner, memory_episodes_per_task=8,
                              sample_episodes_per_task=2)
        method.memory = {"A": long_episodes, "B": short_episodes}
        sampled_by_task, _ = method._sample()
        self.assertEqual([episode["length"] for episode in sampled_by_task["A"]], [8, 8])
        self.assertEqual([episode["length"] for episode in sampled_by_task["B"]], [2, 2])
        task_a = self._task_gradient(learner, method, sampled_by_task["A"])
        task_b = self._task_gradient(learner, method, sampled_by_task["B"])
        expected = [gradient_a + gradient_b
                    for gradient_a, gradient_b in zip(task_a, task_b)]
        merged = self._task_gradient(
            learner, method, sampled_by_task["A"] + sampled_by_task["B"])
        candidate = build_method("agem", learner, memory_episodes_per_task=8,
                                 sample_episodes_per_task=2)
        candidate.memory = {"A": long_episodes, "B": short_episodes}
        actual, counts, sampled = candidate.reference_gradient(learner)
        self.assertEqual(counts, {"A": 2, "B": 2})
        self.assertEqual(sampled, 4)
        for got, want in zip(actual, expected):
            self.assertTrue(th.allclose(got, want, atol=1e-8), "equal-weight task sum")
        self.assertTrue(any(not th.allclose(got, old, atol=1e-9)
                            for got, old in zip(actual, merged)),
                        "merged-transition mean must differ from equal task weighting")

    def test_equal_task_lengths_agree_in_direction_with_merged_batch(self):
        th.manual_seed(8)
        learner = ToyLearner()
        episodes_a = [packed_episode(4, seed=300 + index) for index in range(4)]
        episodes_b = [packed_episode(4, seed=400 + index) for index in range(4)]
        method = build_method("agem", learner, memory_episodes_per_task=8,
                              sample_episodes_per_task=2)
        method.memory = {"A": episodes_a, "B": episodes_b}
        sampled_by_task, _ = method._sample()
        task_a = self._task_gradient(learner, method, sampled_by_task["A"])
        task_b = self._task_gradient(learner, method, sampled_by_task["B"])
        equal_sum = [gradient_a + gradient_b
                     for gradient_a, gradient_b in zip(task_a, task_b)]
        merged = self._task_gradient(
            learner, method, sampled_by_task["A"] + sampled_by_task["B"])
        # Equal episode counts and equal lengths: merged loss is the average of
        # the two task losses, so its gradient is half the equal-sum gradient.
        for merged_value, equal_value in zip(merged, equal_sum):
            self.assertTrue(th.allclose(merged_value * 2.0, equal_value, atol=1e-8))

    def test_single_historical_task_matches_previous_single_task_gradient(self):
        th.manual_seed(9)
        learner = ToyLearner()
        episodes = [packed_episode(3, seed=500 + index) for index in range(4)]
        method = build_method("agem", learner, memory_episodes_per_task=4,
                              sample_episodes_per_task=2)
        method.memory = {"A": episodes}
        sampled_by_task, _ = method._sample()
        expected = self._task_gradient(learner, method, sampled_by_task["A"])
        candidate = build_method("agem", learner, memory_episodes_per_task=4,
                                 sample_episodes_per_task=2)
        candidate.memory = {"A": episodes}
        actual, counts, sampled = candidate.reference_gradient(learner)
        self.assertEqual(counts, {"A": 2})
        self.assertEqual(sampled, 2)
        for got, want in zip(actual, expected):
            self.assertTrue(th.allclose(got, want, atol=1e-9))

class AGEMStatisticsTest(unittest.TestCase):
    def test_first_phase_updates_do_not_dilute_conflict_rate(self):
        th.manual_seed(3)
        learner = ToyLearner()
        method = build_method("agem", learner, memory_episodes_per_task=4,
                              sample_episodes_per_task=1)
        for _ in range(100):
            stats = method.after_backward(learner)  # no memory in task A
            self.assertIsNone(stats["agem_conflict_rate"])
            self.assertIsNone(stats["agem_projection_rate"])
        self.assertEqual(method.total_updates, 100)
        self.assertEqual(method.reference_updates, 0)
        method.memory = {"A": [packed_episode(2, seed=1)]}
        reference, _, _ = method.reference_gradient(learner)
        parameters = [parameter for _, parameter in method.agent_parameters(learner)]
        for parameter, gradient in zip(parameters, reference):
            parameter.grad = -gradient.clone()
        stats = method.after_backward(learner)
        self.assertEqual(stats["agem_total_updates"], 101)
        self.assertEqual(stats["agem_reference_updates"], 1)
        self.assertEqual(stats["agem_valid_reference_updates"], 1)
        self.assertEqual(stats["agem_conflicts"], 1)
        self.assertEqual(stats["agem_projections"], 1)
        self.assertEqual(stats["agem_conflict_rate"], 1.0)
        self.assertEqual(stats["agem_projection_rate"], 1.0)
        self.assertAlmostEqual(stats["agem_reference_available_rate"], 1 / 101, places=6)

    def test_sampling_is_balanced_per_task_with_replacement_fill(self):
        learner = ToyLearner()
        method = build_method("agem", learner, memory_episodes_per_task=50,
                              sample_episodes_per_task=3)
        method.memory = {"A": [packed_episode(2, seed=1)],
                         "B": [packed_episode(2, seed=100 + index) for index in range(50)]}
        sampled_by_task, counts = method._sample()
        self.assertEqual(counts, {"A": 3, "B": 3})
        self.assertEqual(len(sampled_by_task["A"]), 3)
        self.assertEqual(len(sampled_by_task["B"]), 3)
        self.assertEqual(sum(len(value) for value in sampled_by_task.values()), 6)

    def test_counters_and_window_roundtrip(self):
        learner = ToyLearner()
        method = build_method("agem", learner, memory_episodes_per_task=2,
                              sample_episodes_per_task=1)
        method.total_updates = 17
        method.reference_updates = 5
        method.valid_reference_updates = 4
        method.zero_reference_updates = 1
        method.conflicts = 3
        method.projections = 2
        method.fallbacks = 1
        method.stats_window_started_after_update = 7
        state = method.state_dict()
        restored = build_method("agem", learner, memory_episodes_per_task=2,
                                sample_episodes_per_task=1)
        restored.load_state_dict(state)
        for name in ("total_updates", "reference_updates", "valid_reference_updates",
                     "zero_reference_updates", "conflicts", "projections", "fallbacks",
                     "stats_window_started_after_update"):
            self.assertEqual(getattr(restored, name), getattr(method, name), name)

    def test_version_one_state_migration_does_not_fabricate_denominator(self):
        learner = ToyLearner()
        method = build_method("agem", learner, memory_episodes_per_task=2,
                              sample_episodes_per_task=1)
        state = method.state_dict()
        state["version"] = 1
        state["counters"] = dict(updates=100, conflicts=9, projections=7)
        state["migrated_legacy_counters"] = None
        restored = build_method("agem", learner, memory_episodes_per_task=2,
                                sample_episodes_per_task=1)
        restored.load_state_dict(state)
        self.assertEqual(restored.total_updates, 100)
        self.assertEqual(restored.stats_window_started_after_update, 100)
        self.assertEqual(restored.reference_updates, 0)
        self.assertEqual(restored.valid_reference_updates, 0)
        self.assertEqual(restored.conflicts, 0)
        self.assertEqual(restored.projections, 0)
        self.assertEqual(restored.migrated_legacy_counters,
                         {"updates": 100, "conflicts": 9, "projections": 7})
        stats = restored._base_stats({}, 0)
        self.assertIsNone(stats["agem_conflict_rate"])
        self.assertIsNone(stats["agem_projection_rate"])

    def test_v2_missing_memory_rng_state_raises(self):
        learner = ToyLearner()
        method = build_method("agem", learner, memory_episodes_per_task=2,
                              sample_episodes_per_task=1)
        state = method.state_dict()
        state.pop("memory_rng_state")
        restored = build_method("agem", learner, memory_episodes_per_task=2,
                                sample_episodes_per_task=1)
        with self.assertRaises(ValueError):
            restored.load_state_dict(state)

    def test_v1_without_rng_marks_discontinuous_sampling(self):
        learner = ToyLearner()
        method = build_method("agem", learner, memory_episodes_per_task=2,
                              sample_episodes_per_task=1)
        state = method.state_dict()
        state["version"] = 1
        state["counters"] = dict(updates=12, conflicts=2, projections=1)
        state.pop("memory_rng_state")
        restored = build_method("agem", learner, memory_episodes_per_task=2,
                                sample_episodes_per_task=1)
        restored.load_state_dict(state)
        self.assertFalse(restored.rng_continuity)
        self.assertIn("cannot be guaranteed", restored.rng_note)
        stats = restored._base_stats({}, 0)
        self.assertEqual(stats["agem_rng_continuity"], 0.0)

    def test_v1_with_rng_restores_sampling_continuity(self):
        learner = ToyLearner()
        method = build_method("agem", learner, memory_episodes_per_task=2,
                              sample_episodes_per_task=1)
        state = method.state_dict()
        state["version"] = 1
        state["counters"] = dict(updates=12, conflicts=2, projections=1)
        restored = build_method("agem", learner, memory_episodes_per_task=2,
                                sample_episodes_per_task=1)
        restored.load_state_dict(state)
        self.assertTrue(restored.rng_continuity)
        self.assertEqual(restored.memory_rng.bit_generator.state,
                         state["memory_rng_state"])

    def test_agem_reference_loss_matches_q_learner_target_math(self):
        th.manual_seed(6)
        learner = ToyLearner()
        episodes = [packed_episode(3, seed=11), packed_episode(2, seed=12)]
        batch = batch_from_episodes(episodes, SCHEME, GROUPS, "cpu")
        loss = agem_td_loss(learner.mac, learner.target_mac, batch, learner.args)

        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float().clone()
        mask[:, 1:] *= 1 - terminated[:, :-1]
        avail = batch["avail_actions"]
        learner.mac.init_hidden(batch.batch_size)
        q = th.stack([learner.mac.forward(batch, t=t)
                      for t in range(batch.max_seq_length)], 1)
        chosen = th.gather(q[:, :-1], 3, actions).squeeze(3).sum(2, keepdim=True)
        with th.no_grad():
            learner.target_mac.init_hidden(batch.batch_size)
            target_q = th.stack([learner.target_mac.forward(batch, t=t)
                                 for t in range(batch.max_seq_length)], 1)[:, 1:]
            target_q[avail[:, 1:] == 0] = -9999999
            live = q.detach().clone()
            live[avail == 0] = -9999999
            next_actions = live[:, 1:].max(3, keepdim=True)[1]
            next_values = th.gather(target_q, 3, next_actions).squeeze(3)
            targets = rewards + learner.args.gamma * (1 - terminated) * next_values.sum(2, keepdim=True)
        expected = (((chosen - targets) * mask) ** 2).sum() / mask.sum()
        self.assertTrue(th.allclose(loss, expected, atol=1e-6))
        target_gradients = th.autograd.grad(loss, list(learner.target_mac.agent.parameters()),
                                            allow_unused=True)
        self.assertTrue(all(gradient is None for gradient in target_gradients))
        method = build_method("agem", learner, memory_episodes_per_task=4,
                              sample_episodes_per_task=1)
        method.memory = {"A": [packed_episode(3, seed=11)]}
        reference, _, _ = method.reference_gradient(learner)
        current_parameters = [parameter for _, parameter in method.agent_parameters(learner)]
        self.assertEqual(len(reference), len(current_parameters))
        for gradient, parameter in zip(reference, current_parameters):
            self.assertEqual(tuple(gradient.shape), tuple(parameter.shape))

    def test_fallback_is_reported_and_not_counted_as_projection(self):
        th.manual_seed(4)
        learner = ToyLearner()
        method = build_method("agem", learner, memory_episodes_per_task=4,
                              sample_episodes_per_task=1)
        method.memory = {"A": [packed_episode(2, seed=1)]}
        parameters = [parameter for _, parameter in method.agent_parameters(learner)]
        for parameter in parameters:
            parameter.grad = th.ones_like(parameter)
        before = [parameter.grad.clone() for parameter in parameters]

        def fallback_project(current, reference):
            stats = dict(agem_dot=-1.0, agem_reference_grad_norm=1.0,
                         agem_grad_norm_before=1.0, agem_conflict=1.0,
                         agem_projected=0.0, agem_fallback=1.0,
                         agem_zero_reference=0.0, agem_projection_scale=0.0,
                         agem_projection_residual=-1.0, agem_grad_norm_after=1.0)
            return [gradient.clone() for gradient in current], stats

        with patch("continual_methods.agem.agem_project", side_effect=fallback_project):
            stats = method.after_backward(learner)
        self.assertEqual(stats["agem_fallbacks"], 1)
        self.assertEqual(stats["agem_projections"], 0)
        self.assertEqual(method.fallbacks, 1)
        self.assertEqual(method.projections, 0)
        for parameter, original in zip(parameters, before):
            self.assertTrue(th.equal(parameter.grad, original))

    def test_task_start_phase_appears_in_agem_stats(self):
        learner = ToyLearner()
        method = build_method("agem", learner, memory_episodes_per_task=2,
                              sample_episodes_per_task=1)
        method.on_task_start(learner, "B", 1)
        stats = method.after_backward(learner)
        self.assertEqual(stats["agem_phase"], 1)
        self.assertEqual(stats["agem_task"], "B")

    def test_revisited_task_excludes_current_task_from_reference_gradient(self):
        th.manual_seed(17)
        learner = ToyLearner()
        method = build_method("agem", learner, memory_episodes_per_task=4,
                              sample_episodes_per_task=2)
        method.memory = {
            "A": [packed_episode(2, seed=1), packed_episode(2, seed=2)],
            "B": [packed_episode(2, seed=3), packed_episode(2, seed=4)],
        }
        method.on_task_start(learner, "A", 2)
        sampled_by_task, counts = method._sample()
        self.assertEqual(counts, {"B": 2})
        self.assertNotIn("A", sampled_by_task)

        reference, ref_counts, sampled = method.reference_gradient(learner)
        self.assertIsNotNone(reference)
        self.assertEqual(ref_counts, {"B": 2})
        self.assertEqual(sampled, 2)

        # If only the revisited current task exists in memory, no projection occurs.
        solo = build_method("agem", learner, memory_episodes_per_task=4,
                            sample_episodes_per_task=2)
        solo.memory = {"A": [packed_episode(2, seed=1), packed_episode(2, seed=2)]}
        solo.on_task_start(learner, "A", 1)
        parameters = [parameter for _, parameter in solo.agent_parameters(learner)]
        before = [th.full_like(parameter, 0.25) for parameter in parameters]
        for parameter, gradient in zip(parameters, before):
            parameter.grad = gradient.clone()
        stats = solo.after_backward(learner)
        self.assertEqual(stats["agem_memory_tasks"], 0)
        self.assertEqual(stats["agem_sampled_episodes"], 0)
        self.assertEqual(stats["agem_reference_updates"], 0)
        for parameter, original in zip(parameters, before):
            self.assertTrue(th.equal(parameter.grad, original))


class RegularizedDiagnosticsTest(unittest.TestCase):
    def test_ewc_and_mas_multi_task_updates_and_phase_diagnostics(self):
        decay = 0.9
        for name in ("ewc", "mas"):
            learner = ToyLearner()
            method = build_method(name, learner, importance_episodes=2)
            method.on_task_start(learner, "A", 0)
            first = method.regularization_loss(learner)
            self.assertIsNone(first)
            values = []
            for task_index, value in enumerate((1.0, 2.0, 4.0)):
                raw = {parameter_name: th.full_like(parameter, value)
                       for parameter_name, parameter in method.agent_parameters(learner)}
                before = method.anchor_offset(learner)
                method.update_state(learner, raw)
                values.append(float(next(iter(method.importance.values())).flatten()[0].item()))
                if task_index == 1:
                    with th.no_grad():
                        for parameter in learner.mac.agent.parameters():
                            parameter.add_(0.01)
            if name == "ewc":
                expected = []
                history = 0.0
                for value in (1.0, 2.0, 4.0):
                    history = decay * history + (1 - decay) * value
                    expected.append(history)
            else:
                expected = []
                history = 0.0
                for _ in (1.0, 2.0, 4.0):
                    history = decay * history + (1 - decay) * 1.0
                    expected.append(history)
            for got, want in zip(values, expected):
                self.assertAlmostEqual(got, want, places=6, msg=name)
            self.assertEqual(method.tasks_seen, 3)
            loss = method.regularization_loss(learner)
            self.assertIsNotNone(loss)
            diagnostics = method.diagnostics(learner)
            self.assertEqual(diagnostics["cl_tasks_seen"], 3)
            self.assertIn("cl_phase", diagnostics)
            self.assertIn("cl_anchor_offset", diagnostics)

    def test_diagnostics_expose_phase_and_anchor(self):
        learner = ToyLearner()
        method = build_method("ewc", learner, importance_episodes=2)
        method.on_task_start(learner, "B", 1)
        stats = method.diagnostics(learner)
        self.assertEqual(stats["cl_phase"], 1)
        self.assertEqual(stats["cl_task"], "B")
        self.assertNotIn("cl_anchor_offset", stats)

class QLearnerCheckpointTest(unittest.TestCase):
    def test_checkpoint_saves_and_strictly_restores_continual_state(self):
        from learners.q_learner import QLearner

        toy = ToyLearner()
        method = build({"name": "ewc"}, toy.args, scheme=SCHEME, groups=GROUPS, seed=5)
        raw = {name: th.ones_like(parameter)
               for name, parameter in method.agent_parameters(toy)}
        method.update_state(toy, raw)

        def holder(method_object):
            optimiser = th.optim.SGD([th.nn.Parameter(th.zeros(1))], lr=0.1)
            value = SimpleNamespace(mac=Mock(), target_mac=Mock(), mixer=None,
                                    optimiser=optimiser, continual_method=method_object)
            value.mac.agent = th.nn.Linear(1, 1)
            return value

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            QLearner.save_models(holder(method), str(path))
            self.assertTrue((path / "continual_method.th").is_file())
            restored = build({"name": "ewc"}, toy.args, scheme=SCHEME, groups=GROUPS, seed=5)
            QLearner.load_models(holder(restored), str(path))
            self.assertEqual(restored.tasks_seen, 1)
            (path / "continual_method.th").unlink()
            with self.assertRaises(FileNotFoundError):
                QLearner.load_models(holder(restored), str(path))


if __name__ == "__main__":
    unittest.main()
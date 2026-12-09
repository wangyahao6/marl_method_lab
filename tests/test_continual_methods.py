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

from continual_methods import build, validate_continual_method
from continual_methods.agem import agem_project
from continual_methods.episodes import batch_from_episodes
from continual_methods.importance import q_output_sensitivity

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


def packed_episode(length, seed=0):
    generator = th.Generator().manual_seed(seed)
    actions = th.randint(0, N_ACTIONS, (length + 1, N_AGENTS, 1), generator=generator)
    return dict(length=length, seed=seed, data=dict(
        obs=th.rand(length + 1, N_AGENTS, OBS_DIM, generator=generator),
        state=th.rand(length + 1, STATE_DIM, generator=generator),
        actions=actions,
        actions_onehot=th.nn.functional.one_hot(actions.squeeze(-1), N_ACTIONS).float(),
        avail_actions=th.ones(length + 1, N_AGENTS, N_ACTIONS, dtype=th.int),
        reward=th.rand(length + 1, 1, generator=generator),
        terminated=th.zeros(length + 1, 1, dtype=th.uint8),
        filled=th.cat((th.ones(length, 1), th.zeros(1, 1))).long(),
    ))


class ToyAgent(th.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = th.nn.Sequential(th.nn.Linear(OBS_DIM * N_AGENTS, 8), th.nn.Tanh(),
                                    th.nn.Linear(8, N_AGENTS * N_ACTIONS))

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
        return output.view(obs.shape[0], N_AGENTS, N_ACTIONS)


class ToyLearner:
    def __init__(self):
        self.mac = ToyMAC(ToyAgent())
        self.target_mac = ToyMAC(ToyAgent())
        self.args = SimpleNamespace(device="cpu", gamma=0.99, double_q=True, n_agents=N_AGENTS)


def build_method(name, learner, **overrides):
    config = {"name": name, **overrides}
    return build(config, learner.args, scheme=SCHEME, groups=GROUPS, seed=11)


class ConfigValidationTest(unittest.TestCase):
    def test_defaults_and_unknown_keys(self):
        self.assertEqual(validate_continual_method({"name": "ewc"})["coef"], 10000.0)
        self.assertEqual(validate_continual_method({"name": "mas"})["normalize_task"], True)
        self.assertEqual(validate_continual_method({"name": "agem"})["sample_episodes_per_task"], 2)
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
        sampled, counts = method._sample()
        self.assertEqual(counts, {"A": 2, "B": 1})
        self.assertEqual(len(sampled), 3)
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
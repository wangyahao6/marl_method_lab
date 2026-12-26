"""Offline unit tests for the MACPro continual-learning method implementation."""
import contextlib
import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch as th

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "drivers" / "continual"))

from components.episode_buffer import EpisodeBatch
from components.transforms import OneHot
from continual_methods import build as build_continual_method
from continual_methods.config import validate_continual_method
from continual_methods.macpro import MACProMethod, MultiHeadEvalAgent, _feature_parameters
from continual_methods.macpro_modules import (
    TransformerEncoder,
    VirtualBuffer,
    WorldModelMLP,
    pack_probing_episode,
    symmetric_kl,
)
from controllers.basic_controller import BasicMAC
from learners.q_learner import QLearner


class _DummyLogger:
    def log_stat(self, *args, **kwargs):
        pass

    class console_logger:
        @staticmethod
        def info(*args, **kwargs):
            pass


def _make_args(n_agents=3, n_actions=5, obs_dim=8, state_dim=12, agent_id_dim=None):
    return SimpleNamespace(
        n_agents=n_agents,
        agent_id_dim=agent_id_dim or n_agents,
        n_actions=n_actions,
        obs_shape=obs_dim,
        state_shape=state_dim,
        rnn_hidden_dim=16,
        agent="single_ff_rnn",
        agent_output_type="q",
        action_selector="epsilon_greedy",
        epsilon_start=0.5,
        epsilon_finish=0.05,
        epsilon_anneal_time=100,
        obs_last_action=True,
        obs_agent_id=True,
        mixer="vdn",
        double_q=True,
        gamma=0.99,
        lr=1e-3,
        optim_alpha=0.99,
        optim_eps=1e-5,
        grad_norm_clip=10.0,
        target_update_interval=200,
        learner_log_interval=1000,
        use_cuda=False,
        device="cpu",
        local_results_path="/tmp",
    )


def _make_scheme(n_agents=3, n_actions=5, obs_dim=8, state_dim=12):
    scheme = {
        "state": {"vshape": state_dim},
        "obs": {"vshape": obs_dim, "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {"vshape": (n_actions,), "group": "agents", "dtype": th.int},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
    }
    groups = {"agents": n_agents}
    preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=n_actions)])}
    return scheme, groups, preprocess


def _make_episode(scheme, groups, preprocess, length=4, *, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    n_agents = groups["agents"]
    n_actions = scheme["avail_actions"]["vshape"][0]
    obs_dim = scheme["obs"]["vshape"]
    state_dim = scheme["state"]["vshape"]
    batch = EpisodeBatch(scheme, groups, 1, length + 2, preprocess=preprocess, device="cpu")
    for t in range(length):
        batch.update(
            {
                "state": [rng.normal(shift, 0.2, size=(state_dim,)).astype(np.float32)],
                "obs": [rng.normal(shift, 0.2, size=(n_agents, obs_dim)).astype(np.float32)],
                "avail_actions": [np.ones((n_agents, n_actions), dtype=np.int64)],
                "actions": [rng.integers(0, n_actions, size=(n_agents, 1))],
                "reward": [(float(rng.normal(0.5, 0.1)),)],
                "terminated": [(1 if t == length - 1 else 0,)],
            },
            ts=t,
        )
    batch.update(
        {
            "state": [rng.normal(shift, 0.2, size=(state_dim,)).astype(np.float32)],
            "obs": [rng.normal(shift, 0.2, size=(n_agents, obs_dim)).astype(np.float32)],
            "avail_actions": [np.ones((n_agents, n_actions), dtype=np.int64)],
        },
        ts=length,
    )
    return batch


class TestMACProMethod(unittest.TestCase):
    def test_config_validation_and_defaults(self):
        cfg = validate_continual_method({"name": "macpro"})
        self.assertEqual(cfg["name"], "macpro")
        self.assertTrue(cfg["reg"])
        self.assertEqual(cfg["reg_coef"], 500.0)
        self.assertFalse(cfg["reset_head"])
        self.assertEqual(cfg["eval_mode"], "ctde")
        with self.assertRaises(ValueError):
            validate_continual_method({"name": "macpro", "eval_mode": "invalid"})
        with self.assertRaises(ValueError):
            validate_continual_method({"name": "macpro", "unknown_key": 1})

    def test_transformer_encoder_poe_and_symmetric_kl(self):
        enc = TransformerEncoder(input_shape=10, z_dim=8, enc_heads=2, enc_depth=2)
        x = th.randn(4, 5, 10)
        mask = th.tensor(
            [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 1, 1, 1, 0]],
            dtype=th.float32,
        ).unsqueeze(-1)
        z, mu_lgvar = enc(x, mask)
        self.assertEqual(z.shape, (4, 8))
        self.assertEqual(mu_lgvar.shape, (4, 16))
        self.assertTrue(th.isfinite(z).all())
        self.assertTrue(th.isfinite(mu_lgvar).all())
        kl = symmetric_kl(mu_lgvar[:2], mu_lgvar[2:], z_dim=8)
        self.assertGreaterEqual(float(kl.item()), 0.0)
        self.assertAlmostEqual(float(symmetric_kl(mu_lgvar[:2], mu_lgvar[:2], z_dim=8).item()), 0.0, places=5)

    def test_virtual_buffer_eviction_and_merge(self):
        vb = VirtualBuffer(capacity=5)
        for i in range(4):
            vb.insert_episode({"id": f"A{i}"}, "A", "A")
        for i in range(2):
            vb.insert_episode({"id": f"B{i}"}, "B", "B")
        self.assertEqual(vb.trajs_in_buffer, 5)
        self.assertTrue(vb.can_sample(2))
        vb.merge_task("A", "C")
        vb.insert_episode({"id": "C0"}, "A", "C")
        self.assertEqual(vb.n_big_buffers(), 2)
        self.assertEqual(vb.n_small_buffers(), 3)

    def test_feature_regularization_excludes_fc2_and_head_lifecycle(self):
        args = _make_args()
        scheme, groups, preprocess = _make_scheme()
        batch_scheme = EpisodeBatch(scheme, groups, 1, 6, preprocess=preprocess, device="cpu").scheme
        mac = BasicMAC(batch_scheme, groups, args)
        learner = QLearner(mac, batch_scheme, _DummyLogger(), args)
        method = build_continual_method(
            {"name": "macpro", "reg_coef": 10.0, "reset_head": True, "probe_nepisode": 0},
            args,
            scheme=batch_scheme,
            groups=groups,
            seed=42,
        )
        learner.continual_method = method

        # Stage 0: no regularization loss yet
        method.on_task_start(learner, "A", 0)
        self.assertIsNone(method.regularization_loss(learner))
        orig_head_w = mac.agent.fc2.weight.detach().clone()
        method.on_task_end(learner, "A", 0, buffer=None)
        self.assertIn("A", method.task2head)
        self.assertTrue(th.allclose(method.task2head["A"]["weight"], orig_head_w))
        # reset_head=True should have reinitialized fc2
        self.assertFalse(th.allclose(mac.agent.fc2.weight, orig_head_w))

        # Stage 1: mutating fc2 alone must yield zero regularization loss
        method.on_task_start(learner, "B", 1)
        with th.no_grad():
            mac.agent.fc2.weight.add_(5.0)
        loss_only_head = method.regularization_loss(learner)
        self.assertAlmostEqual(float(loss_only_head.item()), 0.0, places=6)

        # Mutating a feature-layer weight must yield reg_coef * delta^2
        with th.no_grad():
            mac.agent.net[0].weight[0, 0] += 1.0
        loss_after_feat = method.regularization_loss(learner)
        self.assertAlmostEqual(float(loss_after_feat.item()), 10.0, places=5)

        # Verify feature_parameters never includes fc2
        feat_names = [n for n, _ in _feature_parameters(mac.agent)]
        self.assertTrue(all(not n.startswith("fc2.") for n in feat_names))

    def test_probing_training_variable_rosters_and_checkpoint_roundtrip(self):
        args = _make_args(n_agents=4, n_actions=6, obs_dim=8, state_dim=16, agent_id_dim=4)
        method = MACProMethod(
            validate_continual_method(
                {
                    "name": "macpro",
                    "z_dim": 8,
                    "enc_heads": 2,
                    "enc_depth": 2,
                    "probing_batch_size": 2,
                    "update_probing_interval": 1,
                    "save_head_interval": 1,
                    "probe_nepisode": 2,
                }
            ),
            args,
            seed=7,
            state_dim=16,
            obs_dim=8,
            n_actions=6,
            max_agents=4,
        )
        # Task A has 2 agents & state_dim 10; Task B has 4 agents & state_dim 16
        sA, gA, pA = _make_scheme(n_agents=2, n_actions=6, obs_dim=8, state_dim=10)
        sB, gB, pB = _make_scheme(n_agents=4, n_actions=6, obs_dim=8, state_dim=16)
        b_scheme = EpisodeBatch(sB, gB, 1, 6, preprocess=pB, device="cpu").scheme
        mac = BasicMAC(b_scheme, gB, args)
        learner = QLearner(mac, b_scheme, _DummyLogger(), args)

        method.on_task_start(learner, "A", 0)
        for i in range(3):
            ep = _make_episode(sA, gA, pA, length=4, seed=10 + i, shift=-1.0)
            method.on_episode_end(learner, ep, t_env=(i + 1) * 4, task="A", phase=0)
        method.on_task_end(learner, "A", 0, buffer=None)

        method.on_task_start(learner, "B", 1)
        stats = {}
        for i in range(3):
            ep = _make_episode(sB, gB, pB, length=5, seed=20 + i, shift=1.0)
            stats = method.on_episode_end(learner, ep, t_env=20 + (i + 1) * 5, task="B", phase=1)
        self.assertIn("macpro_rec_loss", stats)
        self.assertIn("macpro_approx_loss", stats)
        self.assertEqual(set(method.task2center_z.keys()), {"A", "B"})

        # Round-trip checkpoint persistence
        saved = method.state_dict()
        restored = MACProMethod(method.config, args, seed=99)
        restored.load_state_dict(saved)
        self.assertEqual(set(restored.task2head.keys()), set(method.task2head.keys()))
        self.assertEqual(set(restored.task2center_z.keys()), {"A", "B"})
        self.assertTrue(th.allclose(restored.task2center_z["A"], method.task2center_z["A"]))
        self.assertEqual(restored.probing_updates, method.probing_updates)

    def test_multihead_eval_agent_and_ctde_probing(self):
        args = _make_args(n_agents=3, n_actions=5, obs_dim=8, state_dim=12)
        scheme, groups, preprocess = _make_scheme(n_agents=3, n_actions=5, obs_dim=8, state_dim=12)
        b_scheme = EpisodeBatch(scheme, groups, 1, 6, preprocess=preprocess, device="cpu").scheme
        mac = BasicMAC(b_scheme, groups, args)

        # Create two distinct heads with clearly different biases
        head_a = {"weight": th.zeros_like(mac.agent.fc2.weight), "bias": th.full((5,), 1.0)}
        head_b = {"weight": th.zeros_like(mac.agent.fc2.weight), "bias": th.full((5,), -2.0)}
        wrapped = MultiHeadEvalAgent(mac.agent, {"A": head_a, "B": head_b}, ["A", "B", "A"])
        h0 = wrapped.init_hidden().expand(1, 3, -1)
        inp = th.zeros((3, mac.agent.net[0].in_features))
        q, _ = wrapped(inp, h0)
        self.assertTrue(th.allclose(q[0], th.full((5,), 1.0)))
        self.assertTrue(th.allclose(q[1], th.full((5,), -2.0)))
        self.assertTrue(th.allclose(q[2], th.full((5,), 1.0)))

        # Test CTDE probing selection with a mock runner returning episodes near center A
        method = MACProMethod(
            validate_continual_method({"name": "macpro", "z_dim": 8, "enc_heads": 2, "enc_depth": 2, "probe_nepisode": 2}),
            args,
            scheme=b_scheme,
            groups=groups,
            seed=123,
        )
        method.task2head = {"A": head_a, "B": head_b}
        sample_ep = _make_episode(scheme, groups, preprocess, length=4, seed=5, shift=0.0)
        ind_mu = method._encode_individual_mu(sample_ep)
        method.task2center_z = {"A": ind_mu.mean(dim=0), "B": ind_mu.mean(dim=0) + 50.0}

        class _FakeRunner:
            def __init__(self):
                self.mac = BasicMAC(b_scheme, groups, args)

            def run(self, test_mode=False):
                return sample_ep

        @contextlib.contextmanager
        def _fake_probe_runner(task, agent_state, seed_offset=920000):
            yield _FakeRunner()

        pred_tasks, meta = method.select_eval_heads(
            mac.agent.state_dict(), "A", probe_runner_fn=_fake_probe_runner, eval_mode="ctde"
        )
        self.assertEqual(pred_tasks, ["A", "A", "A"])
        self.assertEqual(meta["macpro_eval_mode"], "ctde")
        self.assertAlmostEqual(meta["macpro_probe_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()

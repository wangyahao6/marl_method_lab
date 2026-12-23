"""Tests for the refactored multi-version QMIX implementation.

Covers:
1. Forward/backward passes and exact monotonicity (dQ_tot / dQ_i >= 0) for
   ``qmix``, ``qmix_padded`` and ``qmix_attn`` (including variable-scale inputs,
   zero-padding, agent masking, permutation invariance, and 1/2 hypernet layers).
2. Joint QMIX + IGAPR single-backward update (updating both agent and mixer).
3. Checkpoint save/restore including ``mixer.th`` and ``target_mixer`` sync.
4. TS5 action-preference protocol validation.
"""
import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch as th

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "src"), str(ROOT / "drivers/continual")):
    if path not in sys.path:
        sys.path.insert(0, path)

from components.episode_buffer import EpisodeBatch, ReplayBuffer
from components.transforms import OneHot
from controllers.basic_controller import BasicMAC
from drivers.continual.memory import PreferenceHistory
from drivers.continual.memory.cpr_simple import initialize_pool
from drivers.continual.memory.episodes import pack_episode
from learners.action_set_preference import unroll
from learners.q_learner import QLearner
from learners.ranking_preference import RankingPreference
from modules.mixers.qmix import (
    AttentionQMixer,
    PaddedQMixer,
    PopulationQMixer,
    QMixer,
    build_qmix_mixer,
    mix_q_values,
)
from utils.logging import Logger


def _load_flat_yaml(path):
    """Parse simple key: value YAML presets without requiring PyYAML."""
    try:
        import yaml  # type: ignore
        return yaml.safe_load(path.read_text())
    except ModuleNotFoundError:
        result = {}
        for raw_line in path.read_text().splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            key, val = line.split(":", 1)
            key, val = key.strip(), val.strip()
            if val == "{}":
                result[key] = {}
            elif val.lower() == "true":
                result[key] = True
            elif val.lower() == "false":
                result[key] = False
            elif val.lower() == "null":
                result[key] = None
            elif (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                result[key] = val[1:-1]
            else:
                try:
                    result[key] = int(val)
                except ValueError:
                    try:
                        result[key] = float(val)
                    except ValueError:
                        result[key] = val
        return result


def _make_args(algorithm="qmix_1ff", *, n_agents=4, n_actions=6, obs_shape=12,
               state_shape=20, max_agents=None, max_state_shape=None, **overrides):
    cfg = _load_flat_yaml(ROOT / "src/config/default.yaml")
    from utils.algorithm_presets import load_algorithm_preset
    cfg.update(load_algorithm_preset(ROOT, algorithm))
    cfg.update(
        n_agents=n_agents,
        n_actions=n_actions,
        obs_shape=obs_shape,
        state_shape=state_shape,
        max_agents=max_agents if max_agents is not None else n_agents,
        max_state_shape=max_state_shape if max_state_shape is not None else state_shape,
        use_cuda=False,
        device="cpu",
        batch_size=4,
        buffer_size=16,
        target_update_interval=2,
        learner_log_interval=100000,
    )
    cfg.update(overrides)
    return SimpleNamespace(**cfg)


def _make_scheme_and_buffer(n_agents, n_actions, obs_shape, state_shape,
                            episode_limit=6, capacity=8):
    scheme = {
        "state": {"vshape": state_shape},
        "obs": {"vshape": obs_shape, "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {"vshape": (n_actions,), "group": "agents", "dtype": th.int},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
    }
    groups = {"agents": n_agents}
    preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=n_actions)])}
    buf = ReplayBuffer(scheme, groups, capacity, episode_limit + 1, preprocess=preprocess, device="cpu")
    return buf.scheme, groups, preprocess, buf


def _fill_buffer(buf, n_episodes=6, steps=5, seed=0):
    rng = np.random.default_rng(seed)
    n_agents = buf.groups["agents"]
    obs_dim = buf.scheme["obs"]["vshape"]
    state_dim = buf.scheme["state"]["vshape"]
    n_actions = buf.scheme["avail_actions"]["vshape"][0]
    raw_scheme = {k: v for k, v in buf.scheme.items() if k not in ("filled", "actions_onehot")}
    for _ in range(n_episodes):
        ep = EpisodeBatch(raw_scheme, buf.groups, 1, buf.max_seq_length,
                          preprocess=buf.preprocess, device="cpu")
        for t in range(steps):
            avail = np.ones((n_agents, n_actions), dtype=np.int64)
            actions = rng.integers(0, n_actions, size=(n_agents,))
            ep.update({
                "state": [rng.standard_normal(state_dim).astype(np.float32)],
                "obs": [rng.standard_normal((n_agents, obs_dim)).astype(np.float32)],
                "avail_actions": [avail],
                "actions": [actions],
                "reward": [(float(rng.standard_normal()),)],
                "terminated": [(1 if t == steps - 1 else 0,)],
            }, ts=t)
        ep.update({
            "state": [rng.standard_normal(state_dim).astype(np.float32)],
            "obs": [rng.standard_normal((n_agents, obs_dim)).astype(np.float32)],
            "avail_actions": [np.ones((n_agents, n_actions), dtype=np.int64)],
        }, ts=steps)
        buf.insert_episode_batch(ep)
    return buf


def _make_learner(algorithm="qmix_1ff", *, n_agents=4, n_actions=6, obs_shape=12,
                  state_shape=20, max_agents=None, max_state_shape=None, **overrides):
    args = _make_args(
        algorithm, n_agents=n_agents, n_actions=n_actions, obs_shape=obs_shape,
        state_shape=state_shape, max_agents=max_agents, max_state_shape=max_state_shape,
        **overrides,
    )
    scheme, groups, preprocess, buf = _make_scheme_and_buffer(
        n_agents, n_actions, obs_shape, state_shape,
    )
    mac = BasicMAC(scheme, groups, args)
    logger = Logger(logging.getLogger(f"test_{algorithm}"))
    learner = QLearner(mac, scheme, logger, args)
    return learner, args, scheme, groups, preprocess, buf


class TestQMIXVariants(unittest.TestCase):
    def test_population_mixer_across_rosters(self):
        args = SimpleNamespace(mixer="qmix_population", hypernet_embed=16, mixing_embed_dim=8)
        mixer = build_qmix_mixer(args)
        self.assertIsInstance(mixer, PopulationQMixer)
        for n, e in ((3, 3), (5, 6)):
            q = th.randn(2, 4, n, requires_grad=True)
            allies = th.rand(2, 4, n, 8)
            enemies = th.rand(2, 4, e, 7)
            last = th.zeros(2, 4, n, 6 + e)
            last[..., 6] = 1

            def total(order):
                state = th.cat((allies[:, :, order].flatten(2), enemies.flatten(2),
                                last[:, :, order].flatten(2)), dim=-1)
                return mix_q_values(mixer, q[:, :, order], state)

            value = total(th.arange(n))
            self.assertEqual(value.shape, (2, 4, 1))
            th.testing.assert_close(value, total(th.arange(n).flip(0)))
            value.sum().backward()
            self.assertTrue((q.grad >= 0).all())

    def test_standard_qmix_forward_backward_monotonicity(self):
        th.manual_seed(0)
        for hypernet_layers in (1, 2):
            args = _make_args("qmix", n_agents=5, state_shape=24,
                              mixing_embed_dim=16, hypernet_layers=hypernet_layers,
                              hypernet_embed=32)
            mixer = build_qmix_mixer(args)
            self.assertIsInstance(mixer, QMixer)
            qs = th.randn(3, 4, 5, requires_grad=True)
            states = th.randn(3, 4, 24)
            q_tot = mix_q_values(mixer, qs, states)
            self.assertEqual(tuple(q_tot.shape), (3, 4, 1))
            q_tot.sum().backward()
            self.assertTrue(bool((qs.grad >= -1e-7).all().item()))
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item() > 0
                                for p in mixer.parameters()))

    def test_padded_qmix_variable_scale_slicing_and_mask(self):
        th.manual_seed(1)
        args = _make_args("qmix_padded", n_agents=3, state_shape=14,
                          max_agents=8, max_state_shape=30, mixing_embed_dim=16)
        mixer = build_qmix_mixer(args)
        self.assertIsInstance(mixer, PaddedQMixer)
        for n_cur, s_cur in ((3, 14), (5, 22), (8, 30)):
            qs = th.randn(2, 4, n_cur, requires_grad=True)
            states = th.randn(2, 4, s_cur)
            q_tot = mix_q_values(mixer, qs, states)
            self.assertEqual(tuple(q_tot.shape), (2, 4, 1))
            q_tot.sum().backward()
            self.assertTrue(bool((qs.grad >= -1e-7).all().item()))

        # Masked agent must have zero gradient contribution.
        qs = th.randn(2, 3, 5, requires_grad=True)
        states = th.randn(2, 3, 20)
        mask = th.tensor([[[1, 1, 1, 0, 0]] * 3] * 2, dtype=th.float32)
        q_tot = mix_q_values(mixer, qs, states, agent_mask=mask)
        q_tot.sum().backward()
        self.assertEqual(float(qs.grad[:, :, 3:].abs().max().item()), 0.0)
        self.assertTrue(bool((qs.grad[:, :, :3] >= -1e-7).all().item()))

    def test_attention_qmix_arbitrary_scale_permutation_and_monotonicity(self):
        th.manual_seed(2)
        args = _make_args("qmix_attn", n_agents=3, obs_shape=10, state_shape=18,
                          mixing_embed_dim=16, attn_embed_dim=32, attn_heads=4)
        mixer = build_qmix_mixer(args)
        self.assertIsInstance(mixer, AttentionQMixer)
        # Works for arbitrary n_agents including counts larger than init n_agents.
        for n_cur in (2, 5, 11):
            qs = th.randn(2, 3, n_cur, requires_grad=True)
            obs = th.randn(2, 3, n_cur, 10)
            q_tot = mix_q_values(mixer, qs, states=None, obs=obs)
            self.assertEqual(tuple(q_tot.shape), (2, 3, 1))
            q_tot.sum().backward()
            self.assertTrue(bool((qs.grad >= -1e-7).all().item()))

        # Permutation invariance in (agent_qs, obs).
        qs = th.randn(2, 3, 6)
        obs = th.randn(2, 3, 6, 10)
        perm = th.tensor([4, 1, 5, 0, 3, 2])
        q_orig = mix_q_values(mixer, qs, states=None, obs=obs)
        q_perm = mix_q_values(mixer, qs[:, :, perm], states=None, obs=obs[:, :, perm, :])
        self.assertTrue(th.allclose(q_orig, q_perm, atol=1e-5))


class TestQMIXIntegration(unittest.TestCase):
    def test_qmix_igapr_joint_backward_and_checkpoint_restore(self):
        th.manual_seed(3)
        for alg in ("qmix", "qmix_1ff", "qmix_padded", "qmix_attn"):
            learner, args, scheme, groups, _, buf = _make_learner(
                alg, n_agents=4, n_actions=6, obs_shape=12, state_shape=20,
                max_agents=6, max_state_shape=28,
            )
            _fill_buffer(buf, n_episodes=6, steps=5, seed=7)
            batch = buf.sample(4)

            # Build a minimal IGAPR preference pool from the buffer episodes.
            episodes = []
            for idx in range(4):
                single = buf[idx:idx + 1]
                ep = pack_episode(single, 5, seed=1, index=idx, won=True)
                ep["data"]["old_q_values"] = unroll(learner.mac, single, 6)[0].detach()
                episodes.append(ep)
            pool = initialize_pool(dict(task="T0", phase=0, reference_checkpoint="ckpt", episodes=episodes), 1.0)
            history = PreferenceHistory()
            history[0] = pool
            from action_set_protocol import CPR_MARGIN_DEFAULTS
            ranking_cfg = dict(
                CPR_MARGIN_DEFAULTS,
                k=1, weight=1.0, batch_episodes=2, batch_episodes_per_task=2,
            )
            pref = RankingPreference(
                "tkpr_cpr_simple_truncated_softplus", ranking_cfg,
                np.random.default_rng(0), scheme, groups, lambda row: None,
            )
            pref.history = history

            agent_before = [p.detach().clone() for p in learner.mac.agent.parameters()]
            mixer_before = [p.detach().clone() for p in learner.mixer.parameters()]

            learner.train(batch, t_env=100, episode_num=1, preference=pref)

            agent_changed = any(not th.allclose(a, b) for a, b in zip(agent_before, learner.mac.agent.parameters()))
            mixer_changed = any(not th.allclose(a, b) for a, b in zip(mixer_before, learner.mixer.parameters()))
            self.assertTrue(agent_changed, f"{alg}: agent parameters did not update")
            self.assertTrue(mixer_changed, f"{alg}: mixer parameters did not update")

            # Verify checkpoint save & restore (including mixer.th and target_mixer).
            with tempfile.TemporaryDirectory() as tmp:
                learner.save_models(tmp)
                self.assertTrue((Path(tmp) / "mixer.th").is_file())
                restored, *_ = _make_learner(
                    alg, n_agents=4, n_actions=6, obs_shape=12, state_shape=20,
                    max_agents=6, max_state_shape=28,
                )
                restored.load_models(tmp)
                for (n1, p1), (n2, p2) in zip(
                    learner.mixer.state_dict().items(), restored.mixer.state_dict().items()
                ):
                    self.assertEqual(n1, n2)
                    self.assertTrue(th.allclose(p1, p2))
                for (n1, p1), (n2, p2) in zip(
                    restored.mixer.state_dict().items(), restored.target_mixer.state_dict().items()
                ):
                    self.assertTrue(th.allclose(p1, p2))

    def test_ts5_protocol(self):
        import action_set_protocol

        ts5_raw = json.loads(
            (ROOT / "configs/continual/action_preference/ts5/tkpr_cpr_1m.json").read_text()
        )
        for alg in ("qmix", "qmix_1ff", "qmix_padded", "qmix_attn"):
            validated = action_set_protocol.validate(
                ts5_raw, alg, "tkpr_cpr_simple_truncated_softplus"
            )
            self.assertEqual(validated["algorithm"], alg)


if __name__ == "__main__":
    unittest.main()

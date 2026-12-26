"""Unit, protocol, and end-to-end driver tests for CLEAR-style Value Cloning."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch as th

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "drivers/continual"))

from common.value_cloning import DEFAULTS, METHOD, validate_settings
from learners.value_cloning import ValueCloningPreference, value_cloning_loss, value_cloning_statistics
import action_set_protocol
import smac_sequence_protocol
from scripts.launchers import shared_prefix


class ValueCloningMathTest(unittest.TestCase):
    def test_validate_settings(self):
        self.assertEqual(validate_settings({}), {"weight": 1.0})
        self.assertEqual(validate_settings({"weight": 0.25}), {"weight": 0.25})
        self.assertEqual(validate_settings({"weight": 0}), {"weight": 0})
        for bad in ({"weight": -0.1}, {"weight": float("nan")}, {"weight": float("inf")},
                    {"weight": True}, {"weight": "1.0"}, {"weight": 1.0, "extra": 2}, []):
            with self.assertRaises(ValueError):
                validate_settings(bad)

    def test_masked_mse_and_diagnostics_hand_checked(self):
        # Shape [B=1, T=2, A=2, Act=3]
        # (t=0, a=0): decision=True, legal=[1, 1, 0], cur=[3, 1, 999], ref=[1, 2, nan]
        #   diffs=[+2, -1], state_mse=(4+1)/2 = 2.5, unique top1 ref=1 vs 2 -> action 1, cur argmax=0 -> flipped!
        # (t=0, a=1): decision=True, legal=[0, 1, 0] (single legal action!), cur=[-50, 4, 10], ref=[inf, 1, -inf]
        #   diffs=[+3], state_mse=9/1 = 9.0, not multi-action -> excluded from top1_states
        # (t=1, a=0): decision=True, legal=[1, 1, 1], cur=[5, 2, 1], ref=[5, 2, 1]
        #   diffs=[0, 0, 0], state_mse=0.0, top1 kept!
        # (t=1, a=1): decision=False (dead/padded), legal=[1, 0, 0], cur=[100, 0, 0], ref=[0, 0, 0] -> ignored!
        current_q = th.tensor([[[[3.0, 1.0, 999.0], [-50.0, 4.0, 10.0]],
                                [[5.0, 2.0, 1.0], [100.0, 0.0, 0.0]]]], requires_grad=True)
        reference_q = th.tensor([[[[1.0, 2.0, float("nan")], [float("inf"), 1.0, float("-inf")]],
                                  [[5.0, 2.0, 1.0], [0.0, 0.0, 0.0]]]])
        legal = th.tensor([[[[True, True, False], [False, True, False]],
                            [[True, True, True], [True, False, False]]]])
        decisions = th.tensor([[[True, True], [True, False]]])

        loss, count, summary = value_cloning_loss(current_q, reference_q, legal, decisions)
        expected_loss = (2.5 + 9.0 + 0.0) / 3.0
        self.assertAlmostEqual(float(loss.item()), expected_loss, places=6)
        self.assertEqual(int(count.item()), 3)

        # Backprop: finite gradients ONLY on active legal actions of valid decisions
        loss.backward()
        grad = current_q.grad
        self.assertTrue(th.isfinite(grad).all().item())
        # State (0,0): d/dq = (2/3) * (diff / 2) = diff / 3 -> [+2/3, -1/3, 0]
        self.assertAlmostEqual(float(grad[0, 0, 0, 0]), 2.0 / 3.0, places=6)
        self.assertAlmostEqual(float(grad[0, 0, 0, 1]), -1.0 / 3.0, places=6)
        self.assertEqual(float(grad[0, 0, 0, 2]), 0.0)
        # State (0,1): d/dq = (2/3) * (diff / 1) = +6/3 = +2.0 on action 1, 0 elsewhere
        self.assertEqual(float(grad[0, 0, 1, 0]), 0.0)
        self.assertAlmostEqual(float(grad[0, 0, 1, 1]), 2.0, places=6)
        self.assertEqual(float(grad[0, 0, 1, 2]), 0.0)
        # State (1,0): exact match -> 0 gradient
        self.assertTrue(th.equal(grad[0, 1, 0], th.zeros(3)))
        # State (1,1): non-decision -> 0 gradient
        self.assertTrue(th.equal(grad[0, 1, 1], th.zeros(3)))

        stats = value_cloning_statistics(summary.tolist())
        self.assertAlmostEqual(stats["loss"], expected_loss, places=6)
        self.assertEqual(stats["valid_states"], 3)
        self.assertEqual(stats["decision_states"], 3)
        self.assertEqual(stats["nonzero_loss_states"], 2)
        self.assertEqual(stats["top1_states"], 2)
        self.assertEqual(stats["top1_flips"], 1)
        self.assertAlmostEqual(stats["top1_flip_rate"], 0.5, places=6)
        # Total active legal actions = 2 + 1 + 3 = 6; diffs = [+2, -1, +3, 0, 0, 0]
        self.assertEqual(stats["legal_actions"], 6)
        self.assertAlmostEqual(stats["q_mse"], (4.0 + 1.0 + 9.0) / 6.0, places=6)
        self.assertAlmostEqual(stats["q_mae"], (2.0 + 1.0 + 3.0) / 6.0, places=6)
        self.assertAlmostEqual(stats["q_mean_signed_shift"], (2.0 - 1.0 + 3.0) / 6.0, places=6)

    def test_empty_decisions_returns_zero_without_nan(self):
        current_q = th.randn(1, 2, 2, 4, requires_grad=True)
        reference_q = th.randn(1, 2, 2, 4)
        legal = th.ones(1, 2, 2, 4, dtype=th.bool)
        decisions = th.zeros(1, 2, 2, dtype=th.bool)
        loss, count, summary = value_cloning_loss(current_q, reference_q, legal, decisions)
        self.assertEqual(float(loss.item()), 0.0)
        self.assertEqual(int(count.item()), 0)
        stats = value_cloning_statistics(summary.tolist())
        self.assertIsNone(stats["loss"])
        self.assertIsNone(stats["q_mse"])
        self.assertIsNone(stats["top1_flip_rate"])


    def test_collect_from_buffer_top_return_window_and_recency(self):
        from components.episode_buffer import ReplayBuffer
        from drivers.continual.memory.collection import collect_from_buffer

        scheme = {
            "state": {"vshape": 2},
            "obs": {"vshape": 2, "group": "agents"},
            "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
            "actions_onehot": {"vshape": (3,), "group": "agents"},
            "avail_actions": {"vshape": (3,), "group": "agents", "dtype": th.int},
            "reward": {"vshape": (1,)},
            "terminated": {"vshape": (1,), "dtype": th.uint8},
        }
        groups = {"agents": 2}
        buf = ReplayBuffer(scheme, groups, buffer_size=4, max_seq_length=3, device="cpu")
        # Insert 6 episodes into circular buffer of size 4 -> surviving chronological returns: [1.0, 5.0, 3.0, 5.0]
        # Buffer slots after 6 inserts (buffer_index=2): slot 2 (1.0), slot 3 (5.0), slot 0 (3.0), slot 1 (5.0)
        for idx, ret in enumerate([10.0, 9.0, 1.0, 5.0, 3.0, 5.0]):
            ep = ReplayBuffer(scheme, groups, buffer_size=1, max_seq_length=3, device="cpu")
            ep.update({
                "state": th.full((1, 2), float(idx)),
                "obs": th.full((1, 2, 2), float(idx + 1)),
                "actions": th.zeros((1, 2, 1), dtype=th.long),
                "actions_onehot": th.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]),
                "avail_actions": th.ones((1, 2, 3), dtype=th.int),
                "reward": th.tensor([[ret]]),
                "terminated": th.tensor([[1]], dtype=th.uint8),
            }, ts=0)
            ep.update({
                "state": th.full((1, 2), float(idx)),
                "obs": th.full((1, 2, 2), float(idx + 1)),
                "avail_actions": th.ones((1, 2, 3), dtype=th.int),
            }, ts=1)
            buf.insert_episode_batch(ep)

        class DummyAgent(th.nn.Module):
            pass

        class DummyMAC:
            def __init__(self):
                self.agent = DummyAgent()
                self.args = SimpleNamespace(device="cpu")
                self.hidden_states = None

            def init_hidden(self, batch_size):
                self.hidden_states = th.zeros(batch_size)

            def forward(self, batch, t):
                # Return obs[..., 0] broadcast across 3 actions so we can verify exact episode alignment
                return batch["obs"][:, t, :, :1].expand(-1, -1, 3)

        mac = DummyMAC()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            settings = dict(batch_episodes=2, success_episodes=2, episode_selection="td_top_return", td_return_window=3)
            pool = collect_from_buffer(mac, buf.scheme, groups, buf, "A", 0, "models/p0/agent.th", settings, out)
            # Tail window=3 over chronological [1.0 (idx2), 5.0 (idx3), 3.0 (idx4), 5.0 (idx5)] -> [5.0 (idx3), 3.0 (idx4), 5.0 (idx5)]
            # Top 2 by (return, recency): idx5 (5.0, obs=6.0) first, then idx3 (5.0, obs=4.0)
            self.assertEqual([ep["episode_return"] for ep in pool["episodes"]], [5.0, 5.0])
            self.assertEqual([ep["recency_rank"] for ep in pool["episodes"]], [2, 0])
            self.assertAlmostEqual(float(pool["episodes"][0]["data"]["old_q_values"][0, 0, 0].item()), 6.0)
            self.assertAlmostEqual(float(pool["episodes"][1]["data"]["old_q_values"][0, 0, 0].item()), 4.0)
            summary = json.loads((out / "action_set_memory/phase0000/summary.json").read_text())
            self.assertEqual(summary["extra_rollout_episodes"], 0)
            self.assertEqual(summary["candidate_episodes"], 3)
            self.assertEqual(summary["stored_episodes"], 2)


class ValueCloningProtocolTest(unittest.TestCase):
    def test_smacv2_protocols_and_shared_prefix_parity_with_pear(self):
        from scripts.launchers.common import load_action_protocol

        vc_raw, vc_parts = load_action_protocol("configs/continual/components/ts5_value_cloning.json")
        pear_raw, _ = load_action_protocol("configs/continual/components/ts5_top1.json")
        self.assertIsNotNone(vc_parts)
        vc_raw_copy = dict(vc_raw)
        vc_alg, vc_method = vc_raw_copy.pop("algorithm"), vc_raw_copy.pop("method")
        pear_raw_copy = dict(pear_raw)
        pear_alg, pear_method = pear_raw_copy.pop("algorithm"), pear_raw_copy.pop("method")

        vc_proto = action_set_protocol.validate(vc_raw_copy, vc_alg, vc_method)
        pear_proto = action_set_protocol.validate(pear_raw_copy, pear_alg, pear_method)
        self.assertEqual(vc_proto["method"], METHOD)
        self.assertEqual(vc_proto["value_cloning"], {"weight": 1.0})
        self.assertEqual(vc_proto["action_set"]["batch_episodes_per_task"], 8)
        # Both PEAR and Value Cloning default to td_top_return (window=1000); legacy topk stays win_only
        self.assertEqual(vc_proto["action_set"]["episode_selection"], "td_top_return")
        self.assertEqual(vc_proto["action_set"]["td_return_window"], 1000)
        self.assertEqual(pear_proto["action_set"]["episode_selection"], "td_top_return")
        self.assertEqual(pear_proto["action_set"]["td_return_window"], 1000)
        topk_proto = action_set_protocol.validate(copy.deepcopy(vc_raw_copy), vc_alg, "topk_preference")
        self.assertEqual(topk_proto["action_set"]["episode_selection"], "win_only")
        self.assertIsNone(topk_proto["action_set"]["td_return_window"])
        action_set_protocol.validate_fork(vc_proto, "shared-branch", "/tmp/fake_parent")

        # Value Cloning and PEAR produce identical Stage-0 td_top_return shared-prefix fingerprints
        from common.prefix_spec import fingerprint, first_stage

        vc_producer = shared_prefix.producer_protocol("action-preference", vc_proto)
        pear_producer = shared_prefix.producer_protocol("action-preference", pear_proto)
        self.assertEqual(vc_producer["action_set"]["episode_selection"], "td_top_return")
        self.assertEqual(vc_producer["action_set"]["td_return_window"], 1000)
        vc_spec = first_stage(ROOT, "action-preference", vc_producer, 2222, False)
        pear_spec = first_stage(ROOT, "action-preference", pear_producer, 2222, False)
        self.assertEqual(vc_spec["memory"]["format"], "td-top-return-old-q")
        self.assertEqual(vc_spec, pear_spec)
        self.assertEqual(fingerprint(vc_spec), fingerprint(pear_spec))
        self.assertTrue(action_set_protocol.matching_shared_protocol(vc_producer, vc_proto))
        self.assertTrue(action_set_protocol.matching_shared_protocol(pear_producer, vc_proto))

        # Explicit win_only override keeps legacy prefix format
        legacy_raw = copy.deepcopy(vc_raw_copy)
        legacy_raw["action_set"] = dict(legacy_raw["action_set"], episode_selection="win_only")
        legacy_vc = action_set_protocol.validate(legacy_raw, vc_alg, vc_method)
        self.assertEqual(legacy_vc["action_set"]["episode_selection"], "win_only")
        self.assertIsNone(legacy_vc["action_set"]["td_return_window"])
        legacy_spec = first_stage(ROOT, "action-preference",
                                  shared_prefix.producer_protocol("action-preference", legacy_vc), 2222, False)
        self.assertEqual(legacy_spec["memory"]["format"], "raw-winning-old-q-and-failed-trajectories")
        self.assertNotEqual(fingerprint(legacy_spec), fingerprint(vc_spec))

        # QMIX backbone is allowed for Value Cloning
        qmix_vc = action_set_protocol.validate(vc_raw_copy, "qmix_1ff", METHOD)
        self.assertEqual(qmix_vc["algorithm"], "qmix_1ff")

        # Rejects ER and continual_method combinations
        with self.assertRaises(ValueError):
            action_set_protocol.validate(dict(vc_raw_copy, replay_on_switch="er"), "vdn_1ff", METHOD)
        with self.assertRaises(ValueError):
            action_set_protocol.validate(
                dict(vc_raw_copy, full_shared_prefix=False, continual_method={"name": "ewc"}),
                "vdn_1ff", METHOD)
        with self.assertRaises(ValueError):
            combined = action_set_protocol.validate(
                dict(vc_raw_copy, continual_method={"name": "ewc"}), "vdn_1ff", METHOD)
            action_set_protocol.validate_fork(combined, "shared-branch", "/tmp/fake_parent")

    def test_smac_sequence_protocols(self):
        from scripts.launchers.common import load_action_protocol

        for rel in ("configs/continual/components/marines_pin_min_value_cloning.json",
                    "configs/continual/components/sz_pin_min_value_cloning.json"):
            raw, _ = load_action_protocol(rel)
            alg, method = raw.pop("algorithm"), raw.pop("method")
            resolved = smac_sequence_protocol.validate(raw, alg, method)
            self.assertEqual(resolved["method"], METHOD)
            self.assertEqual(resolved["algorithm"], "qmix_macpro_attn")
            self.assertEqual(resolved["architecture"], "pin")
            self.assertEqual(resolved["value_cloning"], {"weight": 1.0})
            self.assertEqual(resolved["action_set"]["episode_selection"], "td_top_return")
            self.assertEqual(resolved["action_set"]["td_return_window"], 1000)
            self.assertNotIn("reference_validation", resolved)
            self.assertIn("final_evaluation", resolved)

        ts5_var = json.loads((ROOT / "configs/continual/task_transfer/ts5_var_0p5m.json").read_text())
        resolved_var = smac_sequence_protocol.validate(dict(ts5_var, architecture="padding"), "qmix_attn", METHOD)
        self.assertEqual(resolved_var["value_cloning"], {"weight": 1.0})
        self.assertEqual(resolved_var["action_set"]["episode_selection"], "td_top_return")
        self.assertEqual(resolved_var["action_set"]["td_return_window"], 1000)
        resolved_pear = smac_sequence_protocol.validate(
            dict(ts5_var, architecture="padding"), "qmix_attn", "tkpr_cpr_simple_truncated_softplus")
        self.assertEqual(resolved_pear["action_set"]["episode_selection"], "td_top_return")
        self.assertEqual(resolved_pear["action_set"]["td_return_window"], 1000)
        resolved_topk = smac_sequence_protocol.validate(
            dict(ts5_var, architecture="padding"), "qmix_attn", "topk_preference")
        self.assertEqual(resolved_topk["action_set"]["episode_selection"], "win_only")


def _ensure_offline_sc2_stubs():
    """Install minimal stubs for SC2/smac packages when running offline on non-SC2 hosts."""
    import importlib.util
    import types

    if importlib.util.find_spec("absl") is None and "hetero_environment" not in sys.modules:
        env_mod = types.ModuleType("environment")
        env_mod.seed_distributions = lambda *args, **kwargs: None
        env_mod.build = lambda *args, **kwargs: None
        hetero_mod = types.ModuleType("hetero_environment")
        hetero_mod.ExactProtoss = object
        sys.modules["environment"] = env_mod
        sys.modules["hetero_environment"] = hetero_mod
    if importlib.util.find_spec("smac") is None and "smac" not in sys.modules:
        smac_pkg = types.ModuleType("smac")
        smac_env = types.ModuleType("smac.env")
        smac_sc2 = types.ModuleType("smac.env.starcraft2")
        smac_maps_pkg = types.ModuleType("smac.env.starcraft2.maps")
        smac_maps = types.ModuleType("smac.env.starcraft2.maps.smac_maps")
        smac_env.StarCraft2Env = object
        smac_maps.map_param_registry = {}
        smac_maps.SMACMap = type("SMACMap", (), {})
        smac_maps_pkg.smac_maps = smac_maps
        smac_sc2.maps = smac_maps_pkg
        smac_env.starcraft2 = smac_sc2
        smac_pkg.env = smac_env
        sys.modules["smac"] = smac_pkg
        sys.modules["smac.env"] = smac_env
        sys.modules["smac.env.starcraft2"] = smac_sc2
        sys.modules["smac.env.starcraft2.maps"] = smac_maps_pkg
        sys.modules["smac.env.starcraft2.maps.smac_maps"] = smac_maps


def _compat_torch_load():
    """Preserve Torch 1.x checkpoint loading behavior under Torch 2.6+ default weights_only=True."""
    import inspect

    orig_load = th.load
    supports_weights_only = "weights_only" in inspect.signature(orig_load).parameters

    def _load(*args, **kwargs):
        if supports_weights_only:
            kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    return _load


class ValueCloningEndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        th.set_num_threads(1)
        _ensure_offline_sc2_stubs()

    def test_action_set_driver_three_stages_and_shared_branch(self):
        from test_action_set_preference import PROTOCOL_PATH, ScriptedProtoss, driver, jsonlines

        raw = json.loads(PROTOCOL_PATH.read_text())
        for stage in raw["stages"]:
            stage["steps"] = 16
        raw["evaluation"].update(seeds=[3, 4], episodes_per_seed=1, interval=8)
        raw["action_set"].update(batch_episodes=2, batch_episodes_per_task=2, success_episodes=2,
                                 seed_offsets=[101, 102], attempts_per_seed=4,
                                 second_gap_quantile=0.5, delta_by_task={}, probe_episodes_per_seed=0)
        raw["value_cloning"] = {"weight": 0.5}
        raw["gradient_monitor_interval"] = 0
        raw["full_shared_prefix"] = True
        raw["periodic_seen_tasks"] = True

        original_config = driver.config

        def small_config(proto, seed, out):
            cfg = original_config(proto, seed, out)
            cfg.update(batch_size=2, buffer_size=16, target_update_interval=2,
                       use_cuda=False, device="cpu")
            return cfg

        def make_env(**kwargs):
            env = ScriptedProtoss(**kwargs)
            env.distribution_state = lambda: {}
            env.restore_distribution = lambda state: None
            return env

        vc_proto = action_set_protocol.validate(raw, "qmix_1ff", METHOD)
        prefix_proto = shared_prefix.producer_protocol("action-preference", vc_proto)

        with tempfile.TemporaryDirectory() as tmp:
            prefix_dir = Path(tmp) / "prefix"
            branch_dir = Path(tmp) / "branch"
            prefix_dir.mkdir()
            branch_dir.mkdir()
            with patch.dict(driver.base.environments, {"action_set_protoss": make_env}), \
                 patch.object(driver, "config", small_config), \
                 patch.object(th, "load", _compat_torch_load()):
                driver.train_sequence(prefix_proto, 11, prefix_dir, role="shared-prefix")
                driver.train_sequence(vc_proto, 11, branch_dir, role="shared-branch", parent=prefix_dir)

            status = json.loads((branch_dir / "status.json").read_text())
            self.assertEqual(status["status"], "completed")
            updates = jsonlines(branch_dir / "value_cloning_updates.jsonl")
            self.assertTrue(any(row["preference_participated_update"] for row in updates))
            participated = [row for row in updates if row["preference_participated_update"]]
            sample_hist = participated[-1]["historical_tasks"][0]
            for key in ("loss", "q_mse", "q_rmse", "q_mae", "q_mean_signed_shift", "legal_actions"):
                self.assertIsNotNone(sample_hist[key])

            # Static reference Q: phase0000/success.th must stay bit-identical to prefix
            load = _compat_torch_load()
            prefix_pool = load(prefix_dir / "action_set_memory/phase0000/success.th",
                               map_location="cpu")
            branch_pool = load(branch_dir / "action_set_memory/phase0000/success.th",
                               map_location="cpu")
            for ep_p, ep_b in zip(prefix_pool["episodes"], branch_pool["episodes"]):
                self.assertTrue(th.equal(ep_p["data"]["old_q_values"], ep_b["data"]["old_q_values"]))
            # Both prefix and branch stages use zero-extra-rollout td_top_return from TD buffer
            p0_summary = json.loads((prefix_dir / "action_set_memory/phase0000/summary.json").read_text())
            p1_summary = json.loads((branch_dir / "action_set_memory/phase0001/summary.json").read_text())
            for summary in (p0_summary, p1_summary):
                self.assertEqual(summary["episode_selection"], "td_top_return")
                self.assertEqual(summary["memory_source"], "td_replay_buffer")
                self.assertEqual(summary["extra_rollout_episodes"], 0)
            # No validation-gated refresh log written
            self.assertFalse((branch_dir / "reference_validation.jsonl").exists())

            # Restoring a td_top_return VC branch from a legacy win_only shared-prefix rebuilds Stage-0 from prefix_replay.th
            legacy_raw = copy.deepcopy(raw)
            legacy_raw["action_set"]["episode_selection"] = "win_only"
            legacy_prefix_proto = shared_prefix.producer_protocol(
                "action-preference", action_set_protocol.validate(legacy_raw, "qmix_1ff", "topk_preference"))
            legacy_prefix_dir = Path(tmp) / "legacy_prefix"
            rebuilt_branch_dir = Path(tmp) / "rebuilt_branch"
            legacy_prefix_dir.mkdir()
            rebuilt_branch_dir.mkdir()
            with patch.dict(driver.base.environments, {"action_set_protoss": make_env}),                  patch.object(driver, "config", small_config),                  patch.object(th, "load", _compat_torch_load()):
                driver.train_sequence(legacy_prefix_proto, 11, legacy_prefix_dir, role="shared-prefix")
                driver.train_sequence(vc_proto, 11, rebuilt_branch_dir, role="shared-branch", parent=legacy_prefix_dir)
            restore_meta = json.loads((rebuilt_branch_dir / "branch_restore.json").read_text())
            self.assertTrue(restore_meta["rebuilt_memory_from_parent"])
            rebuilt_summary = json.loads((rebuilt_branch_dir / "action_set_memory/phase0000/summary.json").read_text())
            self.assertEqual(rebuilt_summary["episode_selection"], "td_top_return")
            self.assertEqual(rebuilt_summary["memory_source"], "td_replay_buffer")
            self.assertEqual(rebuilt_summary["extra_rollout_episodes"], 0)

    def test_smac_sequence_driver_padding_qmix_and_fork(self):
        import test_smac_sequence_driver as seq_test

        driver = seq_test.driver
        proto = dict(
            id="smac_seq_vc_padding_qmix", group="marines", algorithm="qmix_attn", architecture="padding",
            method=METHOD, tasks=["5m_vs_6m", "13m"],
            stages=[dict(task="5m_vs_6m", steps=24), dict(task="13m", steps=24)],
            sizes=dict(max_agents=seq_test.MAX_AGENTS, max_enemies=seq_test.MAX_ENEMIES,
                       n_actions=6 + seq_test.MAX_ENEMIES),
            evaluation=dict(seeds=[91101], episodes_per_seed=1, interval=12, task_seed_stride=0),
            action_set=dict(batch_episodes=2, batch_episodes_per_task=2, success_episodes=2,
                            seed_offsets=[301001, 302001], attempts_per_seed=2,
                            probe_episodes_per_seed=0, margin=0.0),
            value_cloning=dict(weight=0.5),
            epsilon_on_switch="per_task", replay_on_switch="ft", buffer_size=16,
            sc2_game_version="4.10",
        )
        original_config = driver.config

        def small_config(p, seed, out):
            cfg = original_config(p, seed, out)
            cfg.update(batch_size=2, buffer_size=16, target_update_interval=2,
                       use_cuda=False, device="cpu")
            return cfg

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run_padding_vc"
            out.mkdir()
            prefix_dir = Path(tmp) / "prefix_padding"
            fork_dir = Path(tmp) / "fork_padding_vc"
            prefix_dir.mkdir()
            fork_dir.mkdir()
            prefix_proto = dict(proto, prefix_only=True,
                                method="tkpr_cpr_simple_truncated_softplus",
                                tkpr_cpr_simple_truncated_softplus=dict(
                                    k=1, weight=1.0, temperature=1.0, min_gap=0.5, q_scale_floor=0.1, margin=0.5))
            fork_proto = dict(proto, fork_from=str(prefix_dir))
            with patch.dict(driver.base.environments, {"smac_sequence": seq_test.FakeSMACSequenceEnv}), \
                 patch.object(driver, "config", small_config), \
                 patch.object(driver, "log_runtime", return_value=dict(
                     sc2path="", maps_dir="", missing=[], parameters=[])), \
                 patch.object(th, "load", _compat_torch_load()):
                driver.train_sequence(proto, 7, out)
                driver.train_sequence(prefix_proto, 7, prefix_dir)
                driver.train_sequence(fork_proto, 7, fork_dir)

            for run_dir in (out, fork_dir):
                status = json.loads((run_dir / "status.json").read_text())
                self.assertEqual(status["status"], "completed")
                vc_lines = [json.loads(line) for line in (run_dir / "value_cloning_updates.jsonl").read_text().splitlines()]
                self.assertTrue(any(row["preference_participated_update"] for row in vc_lines))
                self.assertFalse((run_dir / "reference_validation.jsonl").exists())
            for summary_path in (
                out / "action_set_memory/phase0000/summary.json",
                prefix_dir / "action_set_memory/phase0000/summary.json",
                fork_dir / "action_set_memory/phase0001/summary.json",
            ):
                summary = json.loads(summary_path.read_text())
                self.assertEqual(summary["episode_selection"], "td_top_return")
                self.assertEqual(summary["memory_source"], "td_replay_buffer")
                self.assertEqual(summary["extra_rollout_episodes"], 0)

    def test_lbf_driver_value_cloning(self):
        import lbf_train

        class FakeLBFEnv:
            episode_limit = 4

            def __init__(self, **kwargs):
                self.task = kwargs.get("task", "bottom")
                self.food_position = (1, 1)
                self.t = 0

            def set_task(self, task):
                self.task = task

            def get_env_info(self):
                return dict(n_agents=2, n_actions=6, state_shape=4, obs_shape=4, episode_limit=4)

            def reset(self):
                self.t = 0

            def get_obs(self):
                return [np.ones(4, dtype=np.float32) * (self.t + 1) for _ in range(2)]

            def get_state(self):
                return np.ones(4, dtype=np.float32)

            def get_avail_actions(self):
                return [[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]]

            def step(self, actions):
                self.t += 1
                done = self.t >= 2
                return float(done), done, dict(success=done)

            def close(self):
                pass

        proto = dict(
            algorithm="vdn_1ff", method=METHOD, replay_on_switch="ft", epsilon_on_switch="per_task",
            stages=[{"task": "bottom", "steps": 8}, {"task": "right", "steps": 8}],
            evaluation=dict(interval=4, seeds=[91101], episodes_per_seed=1, task_seed_stride=100),
            action_set=dict(batch_episodes=2, batch_episodes_per_task=2, success_episodes=2,
                            seed_offsets=[301001, 302001], attempts_per_seed=2),
            value_cloning=dict(weight=0.5),
        )
        original_config = lbf_train.config

        def small_config(p, seed, out):
            cfg = original_config(p, seed, out)
            cfg.update(batch_size=2, buffer_size=16, target_update_interval=2,
                       use_cuda=False, device="cpu")
            return cfg

        import runners.episode_runner as er_mod
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "lbf_vc"
            out.mkdir()
            with patch.dict(er_mod.env_REGISTRY, {"lbf": FakeLBFEnv}), \
                 patch.object(lbf_train, "config", small_config):
                lbf_train.train(proto, 5, out)

            status = json.loads((out / "status.json").read_text())
            self.assertEqual(status["status"], "completed")
            vc_lines = [json.loads(line) for line in (out / "value_cloning_updates.jsonl").read_text().splitlines()]
            self.assertTrue(any(row["preference_participated_update"] for row in vc_lines))
            self.assertFalse((out / "reference_validation.jsonl").exists())
            lbf_summary = json.loads((out / "action_set_memory/phase0000/summary.json").read_text())
            self.assertEqual(lbf_summary["episode_selection"], "td_top_return")
            self.assertEqual(lbf_summary["memory_source"], "td_replay_buffer")
            self.assertEqual(lbf_summary["extra_rollout_episodes"], 0)

    def test_cli_dry_runs(self):
        commands = [
            ["scripts/run.py", "--suite", "smacv2", "--preference-role", "shared-branch",
             "--protocol", "configs/continual/components/ts5_value_cloning.json",
             "--seed", "2222", "--run-id", "dry_ts5_vc_comp", "--dry-run"],
            ["scripts/run.py", "--suite", "smacv2", "--algorithm", "vdn_1ff", "--method", METHOD,
             "--protocol", "configs/continual/action_preference/ts5/vdn_value_cloning_0p5m.json",
             "--preference-role", "shared-branch", "--seed", "2222", "--run-id", "dry_ts5_vc_flat", "--dry-run"],
            ["scripts/run.py", "--suite", "smacv2", "--algorithm", "qmix_1ff", "--method", METHOD,
             "--protocol", "configs/continual/action_preference/alternating/ts1_alt_0p5m_value_cloning.json",
             "--preference-role", "shared-branch", "--seed", "2222", "--run-id", "dry_alt_vc", "--dry-run"],
            ["scripts/run.py", "--suite", "smac",
             "--protocol", "configs/continual/components/marines_pin_min_value_cloning.json",
             "--seed", "2222", "--run-id", "dry_marines_vc", "--dry-run"],
            ["scripts/run.py", "--suite", "smac", "--task", "sz", "--architecture", "padding",
             "--algorithm", "qmix_attn", "--method", METHOD,
             "--seed", "2222", "--run-id", "dry_sz_vc", "--dry-run"],
            ["scripts/run.py", "--suite", "smacv2", "--task", "ts5-var-0.5m", "--architecture", "padding",
             "--algorithm", "qmix_attn", "--method", METHOD,
             "--seed", "2222", "--run-id", "dry_ts5_var_vc", "--dry-run"],
            ["scripts/run.py", "--suite", "lbf", "--method", METHOD,
             "--protocol", "configs/continual/action_preference/lbf/lbf_2m_value_cloning.json",
             "--seed", "2222", "--run-id", "dry_lbf_vc", "--dry-run"],
        ]
        for cmd in commands:
            proc = subprocess.run([sys.executable, *cmd], cwd=str(ROOT), capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"failed {cmd}: {proc.stderr}\n{proc.stdout}")
            plan = json.loads(proc.stdout)
            self.assertEqual(plan["request"]["method"], METHOD)
            self.assertEqual(plan["details"]["protocol"]["value_cloning"], {"weight": 1.0})
            self.assertEqual(plan["details"]["protocol"]["action_set"]["episode_selection"], "td_top_return")
            self.assertEqual(plan["details"]["protocol"]["action_set"]["td_return_window"], 1000)

        pear_commands = [
            ["scripts/run.py", "--suite", "smacv2", "--preference-role", "shared-branch",
             "--protocol", "configs/continual/components/ts5_top1.json",
             "--seed", "2222", "--run-id", "dry_ts5_pear", "--dry-run"],
            ["scripts/run.py", "--suite", "smac",
             "--protocol", "configs/continual/components/marines_pin_min_top1.json",
             "--seed", "2222", "--run-id", "dry_marines_pear", "--dry-run"],
            ["scripts/run.py", "--suite", "lbf", "--method", "tkpr_cpr_simple_truncated_softplus",
             "--protocol", "configs/continual/action_preference/lbf/lbf_2m.json",
             "--seed", "2222", "--run-id", "dry_lbf_pear", "--dry-run"],
        ]
        for cmd in pear_commands:
            proc = subprocess.run([sys.executable, *cmd], cwd=str(ROOT), capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"failed {cmd}: {proc.stderr}\n{proc.stdout}")
            plan = json.loads(proc.stdout)
            self.assertEqual(plan["details"]["protocol"]["action_set"]["episode_selection"], "td_top_return")
            self.assertEqual(plan["details"]["protocol"]["action_set"]["td_return_window"], 1000)


if __name__ == "__main__":
    unittest.main()

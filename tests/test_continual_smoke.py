"""Short scripted-environment smoke tests for the continual-learning baselines.

These runs exercise the real trainer, evaluation, checkpoint and driver code
paths with the toy SMAC-style environment used by the existing action-set
tests.  They are verification runs only and must never be used as results.
"""
import copy
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch as th

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "drivers/continual"))
sys.path.insert(0, str(ROOT / "tests"))
PROTOCOL_PATH = ROOT / "configs/continual/action_preference/examples/vdn_action_set_example.json"
with patch.dict(os.environ, {"MARL_PROTOCOL": str(PROTOCOL_PATH)}):
    import action_set_train as driver
from action_set_protocol import TOPK_DEFAULTS, validate
from continual_methods import build
from continual_methods.episodes import batch_from_episodes, decision_length
from memory.episodes import pack_episode
from test_action_set_preference import ScriptedProtoss, jsonlines


def tiny_protocol(name=None):
    protocol = json.loads(PROTOCOL_PATH.read_text())
    for stage in protocol["stages"]:
        stage["steps"] = 16
    protocol["evaluation"].update(seeds=[3, 4], episodes_per_seed=1, interval=0)
    if name is not None:
        protocol["continual_method"] = {"name": name}
        if name == "agem":
            protocol["continual_method"].update(memory_episodes_per_task=4,
                                                sample_episodes_per_task=1)
    return protocol


class ContinualSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        th.set_num_threads(1)

    def run_protocol(self, name, tmp, interval=0):
        protocol = tiny_protocol(name)
        protocol["evaluation"]["interval"] = interval
        original_config = driver.config

        def tiny_config(*args):
            return dict(original_config(*args), buffer_size=8, batch_size=2)

        out = Path(tmp) / (name or "ft")
        out.mkdir()
        with patch.dict(driver.base.environments, {"action_set_protoss": ScriptedProtoss}), \
                patch.object(driver, "config", tiny_config), \
                patch.object(th.cuda, "is_available", return_value=False):
            with np.testing.suppress_warnings() as quiet:
                quiet.filter(UserWarning)
                driver.train_sequence(validate(protocol, "vdn", "baseline"), 8, out)
        return out

    def test_three_methods_complete_short_sequence_and_save_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("ewc", "mas", "agem"):
                out = self.run_protocol(name, tmp)
                status = json.loads((out / "status.json").read_text())
                self.assertEqual(status["status"], "completed", name)
                retention = json.loads((out / "retention.json").read_text())
                self.assertEqual(len(retention["stages"]), 3, name)
                final = retention["stages"][-1]
                self.assertIsNotNone(final["acc_percent"], name)
                self.assertIsNotNone(final["bwt_pp"], name)
                self.assertIsNotNone(final["fwt_pp"], name)

                updates = jsonlines(out / "continual_method_updates.jsonl")
                self.assertTrue(updates, name)
                first_phase = [row for row in updates if row["phase"] == 0]
                later_phases = [row for row in updates if row["phase"] > 0]
                self.assertTrue(first_phase and later_phases, name)
                if name in ("ewc", "mas"):
                    self.assertTrue(all("cl_regularization_loss" not in row for row in first_phase),
                                    "the first task must not produce a historical penalty")
                    self.assertTrue(any(row.get("cl_regularization_loss", 0.0) > 0.0
                                        for row in later_phases),
                                    "the regularizer must be active after the first task")
                    self.assertTrue(all("cl_anchor_offset" in row for row in later_phases))
                    self.assertTrue(all("cl_td_loss" in row and "cl_reg_td_loss_ratio" in row
                                        for row in later_phases))
                else:
                    self.assertTrue(all(row.get("agem_memory_tasks", 0) == 0 for row in first_phase))
                    self.assertTrue(all(row.get("agem_conflict_rate") is None
                                        for row in first_phase))
                    self.assertTrue(all(row.get("agem_projection_rate") is None
                                        for row in first_phase))
                    self.assertTrue(any(row.get("agem_reference_grad_norm", 0.0) > 0.0
                                        for row in later_phases))
                    self.assertTrue(all("agem_dot" in row and "agem_grad_norm_after" in row
                                        for row in later_phases))

                task_rows = jsonlines(out / "continual_task_updates.jsonl")
                ends = [row for row in task_rows if row["event"] == "task_end"]
                self.assertEqual(len(ends), 3, name)
                if name in ("ewc", "mas"):
                    self.assertEqual([row["tasks_seen"] for row in ends], [1, 2, 3], name)
                else:
                    self.assertEqual([row["memory_total_episodes"] >= 1 for row in ends],
                                     [True, True, True], name)
                    self.assertEqual(len(ends[-1]["memory_episodes_by_task"]), 3, name)

                checkpoints = sorted((out / "models").glob("*/continual_method.th"))
                self.assertEqual(len(checkpoints), 3, name)
                final_state = load_trusted_checkpoint(checkpoints[-1])
                restored = build(tiny_protocol(name)["continual_method"],
                                 SimpleNamespace(device="cpu"))
                restored.load_state_dict(final_state)
                if name in ("ewc", "mas"):
                    self.assertEqual(restored.tasks_seen, 3)
                    self.assertTrue(restored.anchor)
                else:
                    self.assertEqual(len(restored.memory), 3)
                    self.assertEqual(restored.tasks_seen, 3)

    def test_all_seen_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.run_protocol("ewc", tmp, interval=8)
            rows = jsonlines(out / "evaluations.jsonl")
            for step in (8, 16, 24, 32, 40, 48):
                group = [r for r in rows if r.get("nominal_step") == step
                         and r["label"] in ("periodic", "periodic_seen")]
                self.assertEqual(len({r["task"] for r in group}), (step + 15) // 16)
                self.assertEqual(len({r["t_env"] for r in group}), 1)

    def test_plain_ft_baseline_has_no_continual_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.run_protocol(None, tmp)
            self.assertEqual(json.loads((out / "status.json").read_text())["status"], "completed")
            self.assertFalse((out / "continual_method_updates.jsonl").exists())
            self.assertFalse(any((out / "models").glob("*/continual_method.th")))


class ContinualConfigTest(unittest.TestCase):
    def test_ts5_configs_resolve_to_the_requested_method(self):
        for name in ("ewc", "mas", "agem"):
            path = ROOT / f"configs/continual/action_preference/ts5/vdn_{name}_1m.json"
            effective = validate(json.loads(path.read_text()), "vdn_1ff", "baseline")
            self.assertEqual(effective["method"], "baseline")
            self.assertEqual(effective["replay_on_switch"], "ft")
            self.assertEqual(effective["continual_method"]["name"], name)
            self.assertEqual([stage["steps"] for stage in effective["stages"]],
                             [1000000] * 5)
        base = validate(json.loads(
            (ROOT / "configs/continual/action_preference/ts5/vdn_ft_1m.json").read_text()),
            "vdn_1ff", "baseline")
        self.assertNotIn("continual_method", base)
        for name in ("ewc", "mas", "agem"):
            path = ROOT / f"configs/continual/action_preference/ts5/vdn_{name}_0p5m.json"
            effective = validate(json.loads(path.read_text()), "vdn_1ff", "baseline")
            self.assertEqual(effective["continual_method"]["name"], name)
            self.assertEqual([stage["steps"] for stage in effective["stages"]],
                             [500000] * 5)
            self.assertEqual(effective["replay_on_switch"], "ft")

    def test_non_vdn_algorithm_cannot_enable_a_continual_baseline(self):
        protocol = json.loads(
            (ROOT / "configs/continual/action_preference/ts5/vdn_ewc_1m.json").read_text())
        with self.assertRaises(ValueError):
            validate(protocol, "qmix", "baseline")

    def test_preference_method_cannot_enable_a_continual_baseline(self):
        protocol = json.loads(
            (ROOT / "configs/continual/action_preference/ts5/vdn_ewc_1m.json").read_text())
        with self.assertRaises(ValueError):
            validate(protocol, "vdn_1ff", "topk_preference")


class RealEpisodeRunnerSemanticsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        th.set_num_threads(1)

    def test_runner_filled_bootstrap_and_cl_packing(self):
        protocol = tiny_protocol(None)
        effective = validate(protocol, "vdn", "baseline")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                driver.base.environments, {"action_set_protoss": ScriptedProtoss}), patch.object(
                th.cuda, "is_available", return_value=False):
            out = Path(tmp)
            args = SimpleNamespace(**driver.config(effective, 8, out))
            logger = driver.base.Logger(logging.getLogger("real_runner"))
            runner = driver.base.EpisodeRunner(args, logger)
            try:
                info = runner.get_env_info()
                args.n_agents, args.n_actions, args.state_shape = (
                    info["n_agents"], info["n_actions"], info["state_shape"])
                scheme, groups, preprocess = driver.episode_spec(info)
                augmented = driver.augmented_scheme((scheme, groups, preprocess))
                mac = driver.base.controllers[args.mac](augmented, groups, args)
                runner.setup(scheme, groups, preprocess, mac)
                runner.env.set_task("stalker")
                episodes = []
                for _ in range(2):
                    batch = runner.run()
                    transitions = runner.t
                    # td_sample-style truncation to the filled horizon.
                    batch = batch[:, :int(batch.max_t_filled())]
                    self.assertEqual(int(batch["filled"].sum().item()), transitions + 1)
                    self.assertEqual(int(batch["filled"][:, :-1].sum().item()), transitions)
                    episode = pack_episode(batch, decision_length(batch["filled"][0]))
                    self.assertEqual(episode["length"], transitions)
                    self.assertEqual(len(episode["data"]["obs"]), transitions + 1)
                    self.assertTrue(th.equal(episode["data"]["obs"][transitions],
                                             batch["obs"][0, transitions]))
                    self.assertTrue(th.equal(episode["data"]["avail_actions"][transitions],
                                             batch["avail_actions"][0, transitions]))
                    episodes.append(episode)
                # ScriptedProtoss alternates a truncated loss (T=episode_limit)
                # and a natural win (T=2); both keep the bootstrap state.
                self.assertEqual(sorted(episode["length"] for episode in episodes), [2, 4])
                rebuilt = batch_from_episodes(episodes, augmented, groups, "cpu")
                lengths = [episode["length"] for episode in episodes]
                self.assertEqual(rebuilt.episode_decision_lengths, lengths)
                self.assertEqual([int(rebuilt["filled"][index].sum().item())
                                  for index in range(len(episodes))], lengths)
                self.assertEqual(int(rebuilt["filled"][:, :-1].sum().item()), sum(lengths))
            finally:
                runner.close_env()



def load_trusted_checkpoint(path):
    """torch.load compatibility for both torch 1.x and the local torch 2.x."""
    try:
        return th.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return th.load(path, map_location="cpu")


class ForkableScriptedProtoss(ScriptedProtoss):
    """Scripted env with the distribution snapshot API used by full prefixes."""

    def distribution_state(self):
        return {"episodes": self.episodes}

    def restore_distribution(self, state):
        self.episodes = state["episodes"]


class SharedPrefixContinualStateTest(unittest.TestCase):
    """Scripted end-to-end prefix/branch check for the CL state handover."""

    @classmethod
    def setUpClass(cls):
        th.set_num_threads(1)

    def producer_protocol(self, branch_protocol):
        producer = copy.deepcopy(branch_protocol)
        producer["method"] = "topk_preference"
        producer["topk_preference"] = dict(TOPK_DEFAULTS)
        producer["replay_on_switch"] = "ft"
        producer["gradient_monitor_interval"] = 0
        producer.pop("rank_position_diagnostics", None)
        producer["action_set"] = dict(producer["action_set"])
        producer["action_set"].pop("batch_episodes_per_task", None)
        producer["action_set"].pop("refresh_success_episodes", None)
        return validate(producer, "vdn", "topk_preference")

    def test_prefix_branch_transfers_ewc_and_agem_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("ewc", "agem"):
                protocol = tiny_protocol(name)
                protocol["full_shared_prefix"] = True
                # The producer protocol resets gradient monitoring; keep the
                # branch protocol equal so the driver's direct-parent protocol
                # check (the launcher uses a managed-prefix fingerprint instead)
                # can validate the handover path here.
                protocol["gradient_monitor_interval"] = 0
                protocol["action_set"].update(success_episodes=2, attempts_per_seed=2,
                                              seed_offsets=[101, 102], batch_episodes=2)
                branch_protocol = validate(protocol, "vdn", "baseline")
                producer_protocol = self.producer_protocol(protocol)
                original_config = driver.config

                def tiny_config(*args):
                    return dict(original_config(*args), buffer_size=8, batch_size=2)

                root = Path(tmp) / name
                prefix, branch = root / "prefix", root / "branch"
                prefix.mkdir(parents=True)
                branch.mkdir()
                original_load = th.load

                def compat_load(*args, **kwargs):
                    kwargs.setdefault("map_location", "cpu")
                    try:
                        return original_load(*args, **kwargs, weights_only=False)
                    except TypeError:
                        return original_load(*args, **kwargs)

                with patch.dict(driver.base.environments,
                                {"action_set_protoss": ForkableScriptedProtoss}), \
                        patch.object(driver, "config", tiny_config), \
                        patch.object(th.cuda, "is_available", return_value=False), \
                        patch.object(th, "load", new=compat_load):
                    with np.testing.suppress_warnings() as quiet:
                        quiet.filter(UserWarning)
                        driver.train_sequence(producer_protocol, 8, prefix,
                                              role="shared-prefix")
                        state = load_trusted_checkpoint(prefix / "return_state.th")
                        self.assertIn("continual_state", state)
                        self.assertEqual(state["fork_role"], "shared-prefix")
                        driver.train_sequence(branch_protocol, 8, branch,
                                              role="shared-branch", parent=prefix)
                self.assertEqual(json.loads((branch / "status.json").read_text())["status"],
                                 "completed")
                restore = json.loads((branch / "branch_restore.json").read_text())
                self.assertEqual(restore["continual_state_tasks"], 1)
                checkpoints = sorted((branch / "models").glob("*/continual_method.th"))
                # The prefix checkpoint stays in the prefix run; the branch
                # saves its own B and C checkpoints with the inherited state.
                self.assertEqual(len(checkpoints), 2)
                final_state = load_trusted_checkpoint(checkpoints[-1])
                restored = build(protocol["continual_method"], SimpleNamespace(device="cpu"))
                restored.load_state_dict(final_state)
                if name == "ewc":
                    self.assertEqual(restored.tasks_seen, 3)
                    self.assertTrue(restored.anchor)
                else:
                    self.assertEqual(sorted(restored.memory), ["colossus", "stalker", "zealot"])
                    self.assertGreaterEqual(restored.total_updates, 1)
                    self.assertEqual(restored.memory_rng.bit_generator.state,
                                     final_state["memory_rng_state"])

if __name__ == "__main__":
    unittest.main()
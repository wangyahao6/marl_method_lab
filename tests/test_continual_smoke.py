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
from action_set_protocol import validate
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

    def run_protocol(self, name, tmp):
        protocol = tiny_protocol(name)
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
                    self.assertTrue(all("cl_td_loss" in row and "cl_reg_td_ratio" in row
                                        for row in later_phases))
                else:
                    self.assertTrue(all(row.get("agem_memory_tasks", 0) == 0 for row in first_phase))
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
                final_state = th.load(checkpoints[-1], map_location="cpu")
                restored = build(tiny_protocol(name)["continual_method"],
                                 SimpleNamespace(device="cpu"))
                restored.load_state_dict(final_state)
                if name in ("ewc", "mas"):
                    self.assertEqual(restored.tasks_seen, 3)
                    self.assertTrue(restored.anchor)
                else:
                    self.assertEqual(len(restored.memory), 3)
                    self.assertEqual(restored.tasks_seen, 3)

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


if __name__ == "__main__":
    unittest.main()
"""Real LBF CPU smoke tests for VDN, standard QMIX and QMIX-Attn."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch as th

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "drivers/continual")]
import lbf_train
from common.pear import METHOD as PEAR
from common.value_cloning import METHOD as VC
from runners import episode_runner
from src.envs.lbf import LBF, MACProLBF


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class LBFQMIXAttnTest(unittest.TestCase):
    def test_launch_and_held_out_protocol(self):
        for method, replay in ((PEAR, "ft"), ("baseline", "er")):
            command = [sys.executable, "scripts/run.py", "--suite", "lbf", "--architecture",
                       "padding", "--algorithm", "qmix_attn", "--method", method,
                       "--replay-on-switch", replay, "--seed", "2222", "--run-id",
                       "preview_lbf_attn", "--dry-run"]
            result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True)
            plan = json.loads(result.stdout)
            protocol = plan["details"]["protocol"]
            self.assertEqual(protocol["algorithm"], "qmix_attn")
            self.assertEqual(protocol["architecture"], "padding")
            self.assertEqual(protocol["replay_on_switch"], replay)
            self.assertEqual(sum(stage["steps"] for stage in protocol["stages"]), 2000000)
            final = protocol["final_evaluation"]
            self.assertEqual(len(final["seeds"]) * final["episodes_per_seed"], 128)
            self.assertEqual(protocol["action_set"]["episode_selection"],
                             "td_top_return" if method == PEAR else "win_only")
            pia = command.copy()
            pia[pia.index("padding")] = "pia"
            bad = subprocess.run(pia, cwd=ROOT, text=True, capture_output=True)
            self.assertNotEqual(bad.returncode, 0)

    def test_real_lbf_td_preference_replay_and_independent_evaluation(self):
        th.set_num_threads(1)
        original = lbf_train.config

        def small_config(protocol, seed, out):
            cfg = original(protocol, seed, out)
            cfg.update(use_cuda=False, device="cpu", batch_size=2, buffer_size=16,
                       target_update_interval=2)
            return cfg

        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for name, method, replay in (("pear", PEAR, "ft"), ("er", "baseline", "er")):
                with self.subTest(method=name):
                    protocol = read_json(ROOT / "configs/continual/action_preference/lbf/lbf_2m.json")
                    protocol.update(algorithm="qmix_attn", method=method, architecture="padding",
                                    replay_on_switch=replay)
                    protocol["stages"] = [{"task": task, "steps": 150}
                                          for task in ("bottom", "bottomleft", "bottomright")]
                    protocol["evaluation"].update(interval=75, seeds=[91101], episodes_per_seed=1)
                    protocol["action_set"].update(batch_episodes=2, batch_episodes_per_task=2,
                                                  success_episodes=2, td_return_window=4)
                    protocol["reference_validation"] = dict(version=2, comparison="gt",
                        seeds=[97101], episodes_per_seed=1, task_seed_stride=100)
                    if replay == "er":
                        protocol["er_history_episodes_per_task"] = 2
                    out = Path(tmp) / name
                    out.mkdir()
                    (out / "protocol.json").write_text(json.dumps(protocol))
                    (out / "launch.json").write_text(json.dumps({"request":{"suite":"lbf"}}))
                    with patch.dict(episode_runner.env_REGISTRY, {"lbf": LBF}), \
                         patch.object(lbf_train, "config", small_config):
                        lbf_train.train(protocol, 2222, out)
                    status = read_json(out / "status.json")
                    self.assertEqual((status["status"], status["t_env"]), ("completed", 450))
                    self.assertGreater(status["updates"], 0)
                    cfg = read_json(out / "config.json")
                    self.assertEqual((cfg["n_agents"], cfg["obs_shape"], cfg["n_actions"], cfg["mixer"]),
                                     (2, 9, 6, "qmix_attn"))
                    stages = read_json(out / "retention.json")["stages"]
                    self.assertEqual(len(stages), 3)
                    ckpt = [out / stage["checkpoint"] for stage in stages]
                    paths[name] = ckpt
                    states = [th.load(path.parent / "mixer.th", map_location="cpu")
                              for path in ckpt]
                    self.assertTrue(all(th.isfinite(v).all() for state in states for v in state.values()))
                    self.assertTrue(any(not th.equal(states[0][k], states[-1][k]) for k in states[0]))
                    if name == "pear":
                        summary = read_json(out / "action_set_memory/phase0000/summary.json")
                        self.assertEqual(summary["stored_episodes"], 2)
                        self.assertEqual(summary["extra_rollout_episodes"], 0)
                        updates = read_rows(out / f"{PEAR}_updates.jsonl")
                        self.assertTrue(any(r.get("valid_pairs", 0) > 0 or r.get("valid_states", 0) > 0
                                            for r in updates), updates[-1])
                        self.assertTrue((out / f"{PEAR}_q_updates.jsonl").is_file())
                    else:
                        replay_rows = read_rows(out / "replay_samples.jsonl")
                        self.assertTrue(any(r["phase"] == 1 and len(r["sampled_task_episodes"]) > 1
                                            for r in replay_rows))
                    command = [sys.executable, "scripts/evaluate.py", "--run", str(out),
                               "--episodes", "8"]
                    before = {p: p.read_bytes() for p in (out / "status.json", ckpt[-1])}
                    # Exercise the normal final-evaluation launcher on the saved checkpoint.
                    subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True)
                    result = read_json(next(out.glob("evaluation/*/result.json")))
                    self.assertEqual(result["metric"], "success_rate")
                    self.assertEqual(result["episodes_per_task"], 8)
                    self.assertEqual(set(result["tasks"]), {"bottom","bottomleft","bottomright"})
                    for i, task in enumerate(("bottom","bottomleft","bottomright")):
                        row = result["tasks"][task]
                        self.assertEqual(row["episodes"], 8)
                        self.assertEqual(row["successes"], sum(ep["success"] for ep in row["outcomes"]))
                        self.assertEqual({ep["seed"] for ep in row["outcomes"]},
                                         {98101+i*100,98102+i*100,98103+i*100,98104+i*100})
                    self.assertEqual(before, {p: p.read_bytes() for p in before})
            for filename in ("agent.th", "mixer.th"):
                a = th.load(paths["pear"][0].parent / filename, map_location="cpu")
                b = th.load(paths["er"][0].parent / filename, map_location="cpu")
                self.assertEqual(a.keys(), b.keys())
                self.assertTrue(all(th.equal(a[k], b[k]) for k in a),
                                "same-seed A-stage PEAR/ER networks should match")


    def test_standard_backbones_three_methods(self):
        th.set_num_threads(1)
        original = lbf_train.config

        def small_config(protocol, seed, out):
            cfg = original(protocol, seed, out)
            cfg.update(use_cuda=False, device="cpu", batch_size=2, buffer_size=16,
                       target_update_interval=2)
            return cfg

        with tempfile.TemporaryDirectory() as tmp:
            for algorithm in ("vdn", "qmix"):
                first = {}
                memories = {}
                for name, method, replay in (("pear", PEAR, "ft"), ("vc", VC, "ft"), ("er", "baseline", "er")):
                    with self.subTest(algorithm=algorithm, method=name):
                        filename = "lbf_2m_value_cloning.json" if method == VC else "lbf_2m.json"
                        protocol = read_json(ROOT / "configs/continual/action_preference/lbf" / filename)
                        protocol.update(algorithm=algorithm, architecture="padding", method=method,
                                        replay_on_switch=replay)
                        protocol["stages"] = [{"task": task, "steps": 150}
                                              for task in ("bottom", "bottomleft", "bottomright")]
                        protocol["evaluation"].update(interval=75, seeds=[91101], episodes_per_seed=1)
                        protocol["action_set"].update(batch_episodes=2, batch_episodes_per_task=2,
                                                      success_episodes=2, td_return_window=4)
                        if method == PEAR:
                            protocol["reference_validation"] = dict(version=2, comparison="ge",
                                seeds=[97101], episodes_per_seed=1, task_seed_stride=100)
                        if replay == "er":
                            protocol["er_history_episodes_per_task"] = 2
                        out = Path(tmp) / (algorithm + "_" + name)
                        out.mkdir()
                        (out / "protocol.json").write_text(json.dumps(protocol))
                        (out / "launch.json").write_text(json.dumps({"request":{"suite":"lbf"}}))
                        original_collect = lbf_train.collect_memory

                        def capture_initial(*args, **kwargs):
                            pool = original_collect(*args, **kwargs)
                            if args[5] == 0:
                                memories[name] = copy.deepcopy(pool["episodes"])
                            return pool

                        with patch.dict(episode_runner.env_REGISTRY, {"lbf": LBF}), \
                             patch.object(lbf_train, "config", small_config), \
                             patch.object(lbf_train, "collect_memory", capture_initial):
                            lbf_train.train(protocol, 2222, out)
                        status = read_json(out / "status.json")
                        self.assertEqual((status["status"], status["t_env"]), ("completed", 450))
                        self.assertGreater(status["updates"], 0)
                        cfg = read_json(out / "config.json")
                        self.assertEqual((cfg["agent"], cfg["mixer"], cfg["rnn_hidden_dim"]),
                                         ("single_ff_rnn", algorithm, 64))
                        stages = read_json(out / "retention.json")["stages"]
                        a, c = [out / stages[i]["checkpoint"] for i in (0, 2)]
                        first[name] = th.load(a, map_location="cpu")
                        final = th.load(c, map_location="cpu")
                        self.assertTrue(all(th.isfinite(v).all() for v in final.values()))
                        self.assertTrue(any(not th.equal(first[name][k], final[k]) for k in final))
                        if algorithm == "qmix":
                            state = th.load(c.parent / "mixer.th", map_location="cpu")
                            prior = th.load(a.parent / "mixer.th", map_location="cpu")
                            self.assertTrue(all(th.isfinite(v).all() for v in state.values()))
                            self.assertTrue(any(not th.equal(prior[k], state[k]) for k in state))
                        if method != "baseline":
                            summary = read_json(out / "action_set_memory/phase0000/summary.json")
                            self.assertEqual((summary["stored_episodes"], summary["extra_rollout_episodes"]), (2, 0))
                            rows = read_rows(out / f"{method}_updates.jsonl")
                            if method == VC:
                                self.assertTrue(any(r["preference_participated_update"] for r in rows))
                                self.assertFalse((out / "reference_validation.jsonl").exists())
                            else:
                                self.assertTrue(any(r.get("valid_pairs", 0) or r.get("valid_states", 0) for r in rows))
                                self.assertTrue((out / f"{PEAR}_q_updates.jsonl").is_file())
                        else:
                            rows = read_rows(out / "replay_samples.jsonl")
                            self.assertTrue(any(r["phase"] == 1 and len(r["sampled_task_episodes"]) > 1 for r in rows))
                        subprocess.run([sys.executable, "scripts/evaluate.py", "--run", str(out), "--episodes", "8"],
                                       cwd=ROOT, capture_output=True, text=True, check=True)
                        result = read_json(next(out.glob("evaluation/*/result.json")))
                        self.assertEqual(result["episodes_per_task"], 8)
                        self.assertTrue(all(row["episodes"] == 8 for row in result["tasks"].values()))
                for method in ("vc", "er"):
                    self.assertTrue(all(th.equal(first["pear"][k], first[method][k]) for k in first["pear"]))
                for pear, vc in zip(memories["pear"], memories["vc"]):
                    self.assertEqual(pear["buffer_slot"], vc["buffer_slot"])
                    self.assertTrue(th.equal(pear["data"]["old_q_values"], vc["data"]["old_q_values"]))


    def test_lbf_timeout_terminates_without_bootstrap(self):
        import logging
        from types import SimpleNamespace
        from common.runtime import episode_spec
        from utils.logging import Logger

        class NoopMAC:
            def init_hidden(self, batch_size):
                pass

            def select_actions(self, ep_batch, t_ep, t_env, test_mode=False):
                n_agents = ep_batch["obs"].shape[2]
                return th.zeros((ep_batch.batch_size, n_agents), dtype=th.long)

        for env_name, cls, task in (("lbf", LBF, "bottom"), ("lbf_macpro", MACProLBF, "topright")):
            with self.subTest(env=env_name):
                env = cls(task=task, seed=2222)
                env.reset()
                for step in range(env.episode_limit):
                    reward, done, info = env.step([0, 0])
                self.assertEqual(reward, 0.0)
                self.assertTrue(done)
                self.assertEqual(info, {"success": False, "timeout": True})
                self.assertNotIn("episode_limit", info)

                args = SimpleNamespace(
                    env=env_name, env_args=dict(task=task, seed=2222),
                    batch_size_run=1, device="cpu", test_nepisode=1,
                    runner_log_interval=100000,
                )
                runner = episode_runner.EpisodeRunner(args, Logger(logging.getLogger("test_lbf_timeout")))
                scheme, groups, preprocess = episode_spec(runner.get_env_info())
                runner.setup(scheme, groups, preprocess, NoopMAC())
                try:
                    batch = runner.run(test_mode=True)
                    limit = runner.episode_limit
                    self.assertEqual(runner.t, limit)
                    self.assertEqual(int(batch["filled"][0, limit - 1, 0].item()), 1)
                    self.assertEqual(int(batch["terminated"][0, limit - 1, 0].item()), 1)
                    self.assertEqual(int(batch["terminated"][0, :limit - 1, 0].sum().item()), 0)

                    trunc = runner.run(test_mode=True, max_steps=3)
                    self.assertEqual(runner.t, 3)
                    self.assertEqual(int(trunc["terminated"][0, 2, 0].item()), 0)
                finally:
                    runner.close_env()


    def test_lbf_macpro_standard_qmix_dry_run_and_smoke(self):
        th.set_num_threads(1)
        proto_rel = "configs/continual/action_preference/lbf/lbf_macpro_2m.json"
        for method, replay in ((PEAR, "ft"), ("baseline", "er"), ("baseline", "ft")):
            cmd = [
                sys.executable, "scripts/run.py", "--suite", "lbf",
                "--architecture", "padding", "--algorithm", "qmix",
                "--protocol", proto_rel, "--method", method,
                "--replay-on-switch", replay, "--seed", "2222",
                "--run-id", "preview_lbf_macpro_qmix", "--dry-run",
            ]
            res = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, check=True)
            proto = json.loads(res.stdout)["details"]["protocol"]
            self.assertEqual(proto["environment"], "lbf_macpro")
            self.assertEqual(proto["algorithm"], "qmix")
            self.assertEqual(proto["architecture"], "padding")
            self.assertEqual(proto["replay_on_switch"], replay)

        # PIN still rejects the 6-action lbf_2m protocol.
        bad = subprocess.run([
            sys.executable, "scripts/run.py", "--suite", "lbf",
            "--architecture", "pin", "--algorithm", "qmix_macpro_attn",
            "--protocol", "configs/continual/action_preference/lbf/lbf_2m.json",
            "--method", "baseline", "--seed", "2222", "--run-id", "bad_pin", "--dry-run",
        ], cwd=ROOT, text=True, capture_output=True)
        self.assertNotEqual(bad.returncode, 0)

        original = lbf_train.config

        def small_config(protocol, seed, out):
            cfg = original(protocol, seed, out)
            cfg.update(use_cuda=False, device="cpu", batch_size=2, buffer_size=16,
                       target_update_interval=2)
            return cfg

        with tempfile.TemporaryDirectory() as tmp:
            for name, method, replay in (("pear", PEAR, "ft"), ("er", "baseline", "er"), ("ft", "baseline", "ft")):
                with self.subTest(method=name):
                    protocol = read_json(ROOT / proto_rel)
                    protocol.update(algorithm="qmix", architecture="padding", method=method,
                                    replay_on_switch=replay)
                    protocol["stages"] = [{"task": t, "steps": 75} for t in ("topright", "right")]
                    protocol["evaluation"].update(interval=50, seeds=[91101], episodes_per_seed=1)
                    protocol["action_set"].update(batch_episodes=2, batch_episodes_per_task=2,
                                                  success_episodes=2, td_return_window=4)
                    if method == PEAR:
                        protocol["reference_validation"] = dict(
                            version=2, comparison="gt", seeds=[97101], episodes_per_seed=1, task_seed_stride=100)
                    if replay == "er":
                        protocol["er_history_episodes_per_task"] = 2
                    out = Path(tmp) / name
                    out.mkdir()
                    (out / "protocol.json").write_text(json.dumps(protocol))
                    (out / "launch.json").write_text(json.dumps({"request": {"suite": "lbf"}}))
                    with patch.object(lbf_train, "config", small_config):
                        lbf_train.train(protocol, 2222, out)
                    cfg = read_json(out / "config.json")
                    self.assertEqual((cfg["env"], cfg["agent"], cfg["mixer"], cfg["obs_shape"], cfg["n_actions"]),
                                     ("lbf_macpro", "single_ff_rnn", "qmix", 10, 5))
                    subprocess.run([sys.executable, "scripts/evaluate.py", "--run", str(out), "--episodes", "4"],
                                   cwd=ROOT, capture_output=True, text=True, check=True)
                    result = read_json(next(out.glob("evaluation/*/result.json")))
                    self.assertEqual(result["episodes_per_task"], 4)


if __name__ == "__main__":
    unittest.main()

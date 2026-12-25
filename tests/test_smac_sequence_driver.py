"""End-to-end driver check for the SMACSequence suites with a scripted environment.

Runs ``smac_sequence_train.train_sequence`` on two tasks with different real agent
counts (5 and 13) for a few hundred environment steps. The StarCraft II maps are
replaced by ``FakeSMACSequenceEnv``, so the check exercises the driver itself: one
runner/scheme/buffer per task, shared MAC and learner, per-task agent counts,
VDN-FT and IGAPR memory collection plus the ACC/BWT/FWT records.

The real maps are checked on the SC2 host by ``scripts/smac_sequence_env_check.py``.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch as th

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "drivers/continual"))


with patch.dict(os.environ, {"MARL_PROTOCOL": str(ROOT / "configs/continual/smac_sequence/marines.json")}):
    import smac_sequence_train as driver  # noqa: E402

from continual_methods import validate_continual_method  # noqa: E402
import smac_sequence_maps  # noqa: E402

MAX_AGENTS, MAX_ENEMIES = 13, 13
OBS_DIM = 30
STATE_DIM = 12
FAKE_LIMIT = 6


class FakeSMACSequenceEnv:
    """Minimal traditional-SMAC shaped environment for driver plumbing tests."""

    def __init__(self, **kwargs):
        self.map_name = kwargs["map_name"]
        info = smac_sequence_maps.map_info(self.map_name)
        self.max_agents = kwargs["max_agents"]
        self.max_enemies = kwargs["max_enemies"]
        self.n_agents = info["n_agents"]
        self.n_enemies = info["n_enemies"]
        self.n_actions = 6 + self.n_enemies
        self.max_actions = 6 + self.max_enemies
        self.pia = kwargs.get("architecture") == "pia"
        if self.pia:
            self.max_actions = self.n_actions
        self.obs_dim = 9 * (self.n_agents + self.n_enemies) if self.pia else OBS_DIM
        self.state_dim = (8 * self.n_agents + 7 * self.n_enemies + self.n_agents * self.n_actions
                          if kwargs.get("entity_state") else STATE_DIM + self.n_agents)
        self.episode_limit = FAKE_LIMIT
        self.seed = kwargs.get("seed", 0)
        self.rng = np.random.default_rng(self.seed)
        self.t = 0
        self.last_info = {}
        self.won = True

    def layout(self):
        return dict(architecture="pia" if self.pia else "padding", map_name=self.map_name, n_agents=self.n_agents, n_enemies=self.n_enemies,
                    max_agents=self.max_agents, max_enemies=self.max_enemies,
                    n_actions_task=self.n_actions, n_actions=self.max_actions,
                    attack_offset=6, obs_shape=self.obs_dim, raw_obs_shape=self.obs_dim,
                    obs_blocks=dict(move=4, enemy_features=5, ally_features=5, own=1,
                                    enemy_mask=self.max_enemies, ally_mask=self.max_agents,
                                    enemy_rows=self.n_enemies, ally_rows=self.n_agents - 1),
                    state_shape=self.state_dim, episode_limit=self.episode_limit,
                    map_type="marines", unit_type_bits=0, a_race="T", b_race="T")

    def get_env_info(self):
        return dict(n_agents=self.n_agents, n_actions=self.max_actions, obs_shape=self.obs_dim,
                    state_shape=self.state_dim, episode_limit=self.episode_limit,
                    action_layout=self.layout())

    def reset(self):
        self.t = 0
        self.last_info = {}
        return self.get_obs()

    def get_obs(self):
        return [self.rng.random(self.obs_dim).astype(np.float32) for _ in range(self.n_agents)]

    def get_state(self):
        return self.rng.random(self.state_dim).astype(np.float32)

    def get_avail_actions(self):
        actions = np.zeros((self.n_agents, self.max_actions), dtype=np.int32)
        actions[:, :6] = 1
        for enemy in range(self.n_enemies):
            actions[:, 6 + enemy] = (self.rng.random(self.n_agents) < 0.6).astype(np.int32)
        return actions

    def step(self, actions):
        assert len(actions) == self.n_agents
        assert all(0 <= int(action) <= self.n_actions for action in actions), actions
        self.t += 1
        done = self.t >= self.episode_limit
        self.last_info = dict(battle_won=self.won, episode_limit=done)
        return 0.1, done, self.last_info

    def set_task(self, map_name):
        assert map_name == self.map_name

    def close(self):
        pass


def protocol_steps(steps=260):
    return dict(
        id="smac_sequence_driver_check", group="marines", algorithm="vdn_1ff",
        method="topk_preference", tasks=["5m_vs_6m", "13m"],
        stages=[dict(task="5m_vs_6m", steps=steps), dict(task="13m", steps=steps)],
        sizes=dict(max_agents=MAX_AGENTS, max_enemies=MAX_ENEMIES, n_actions=6 + MAX_ENEMIES),
        evaluation=dict(seeds=[91101], episodes_per_seed=1, interval=0, task_seed_stride=0),
        action_set=dict(batch_episodes=1, success_episodes=1,
                        seed_offsets=[301001, 302001], attempts_per_seed=2,
                        probe_episodes_per_seed=0, margin=0.0),
        topk_preference=dict(weight=1.0, temperature=1.0, min_gap=0.5,
                             q_scale_floor=0.1, k=1),
        epsilon_on_switch="per_task", replay_on_switch="ft", buffer_size=40,
        sc2_game_version="4.10")


class DriverSequenceTest(unittest.TestCase):
    def run_driver(self, method, **overrides):
        protocol = dict(protocol_steps(), method=method, **overrides)
        temporary = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, temporary, True)
        out = temporary / "run"
        out.mkdir()
        previous = driver.base.environments["smac_sequence"]
        driver.base.environments["smac_sequence"] = FakeSMACSequenceEnv
        try:
            with patch.dict(os.environ, {"SC2PATH": str(ROOT / "runtime/StarCraftII")}):
                driver.train_sequence(protocol, 2222, out)
        finally:
            driver.base.environments["smac_sequence"] = previous
        return out, protocol

    def test_entity_order_and_history_width(self):
        from types import SimpleNamespace
        from modules.agents.population_attention import PopulationAttention
        from learners.action_set_preference import batch_episodes
        from smac_entities import observations

        # One ally and two enemies. The first enemy is a Zealot (raw bit 0).
        raw = np.zeros((2, 32), dtype=np.float32)
        raw[:, 8:12] = [1, 1, 1, 0]
        raw[:, 16:20] = [1, 1, 0, 1]
        obs = th.tensor(observations(raw, 2, 2, True))
        self.assertEqual(obs[0, -3:].tolist(), [0, 1, 0])
        self.assertEqual(obs[0, -12:-9].tolist(), [0, 0, 1])
        agent = PopulationAttention(None, SimpleNamespace(rnn_hidden_dim=64))
        h = agent.init_hidden().expand(2, -1)
        last = th.zeros(2, 8)
        last[:, 6] = 1
        q, _ = agent((obs, last), h)
        swapped = obs.view(2, 4, 9)[:, [0, 1, 3, 2]].reshape(2, -1)
        order = [0, 1, 2, 3, 4, 5, 7, 6]
        other, _ = agent((swapped, last[:, order]), h)
        self.assertTrue(th.isfinite(q).all() and th.allclose(other, q[:, order]))

        # Replay a non-initial task with different widths from the template.
        scheme = driver.augmented_scheme(driver.episode_spec(
            dict(n_agents=5, n_actions=12, obs_shape=99, state_shape=142)))
        layout = dict(architecture="pia", n_agents=2, obs_shape=36, n_actions=8)
        data = dict(obs=obs[None], actions_onehot=last[None], old_q_values=q[None],
                    avail_actions=th.ones_like(q)[None], terminated=th.zeros(1, 1),
                    filled=th.ones(1, 1))
        batch, _ = batch_episodes([dict(data=data)], scheme, dict(agents=5), "cpu",
                                  pool=dict(layout=layout), include_good=False, include_old_q=True)
        self.assertTrue(th.equal(batch["old_q_values"][0, 0], q))
        self.assertEqual(batch.groups["agents"], 2)

    def test_population_igapr(self):
        method = driver.IGAPR_METHOD
        settings = dict(protocol_steps()["topk_preference"], margin=0.5)
        for algorithm in ("vdn_1ff", "qmix", "qmix_population"):
            with self.subTest(algorithm=algorithm):
                out, _ = self.run_driver(method, algorithm=algorithm, architecture="pia",
                                         action_set=dict(protocol_steps()["action_set"], batch_episodes_per_task=8),
                                         **{method: settings})
                rows = (out / (method + "_updates.jsonl")).read_text().splitlines()
                self.assertTrue(any(row["task"] == "13m" and row["historical_tasks"]
                                    for row in map(json.loads, rows)))

    def test_independent_validation_and_population_mixer(self):
        method = driver.IGAPR_METHOD
        settings = dict(protocol_steps()["topk_preference"], margin=.5, positive_gap=.25, positive_top_k=2)
        validation = dict(version=2, seeds=[92101], episodes_per_seed=2, task_seed_stride=0, comparison="ge")
        out, _ = self.run_driver(method, algorithm="qmix_population", architecture="pia",
                                 action_set=dict(protocol_steps()["action_set"], batch_episodes_per_task=8),
                                 reference_validation=validation, **{method: settings})
        runtime = json.loads((out / "resolved_config.json").read_text())["runtime"]
        self.assertEqual(runtime["mixer"], "qmix_population")
        rows = list(map(json.loads, (out / "reference_validation.jsonl").read_text().splitlines()))
        self.assertEqual([r["purpose"] for r in rows], ["new_pool", "refresh", "new_pool"])
        self.assertEqual({ep["seed"] for r in rows for ep in r["outcomes"]}, {92101})
        update = json.loads((out / (method + "_q_updates.jsonl")).read_text())
        self.assertEqual(update["comparison"], "ge")

    def test_population_prefix_restores_history_and_mixer(self):
        method = driver.IGAPR_METHOD
        options = dict(algorithm="qmix", architecture="pia",
                       reference_validation=dict(version=2, seeds=[92101], episodes_per_seed=1,
                                                 task_seed_stride=0, comparison="ge"),
                       action_set=dict(protocol_steps()["action_set"], batch_episodes_per_task=8))
        options[method] = dict(protocol_steps()["topk_preference"], margin=.5)
        parent, _ = self.run_driver(method, prefix_only=True, **options)
        self.assertEqual(len(json.loads((parent / "retention.json").read_text())["stages"]), 1)
        child, _ = self.run_driver(method, fork_from=str(parent), **options)
        hashes = json.loads((child / "parent.json").read_text())
        self.assertEqual(hashes["original"], hashes["restored"])
        self.assertEqual(len(json.loads((child / "retention.json").read_text())["stages"]), 2)
        self.assertTrue((child / (method + "_q_updates.jsonl")).exists())

    def test_periodic_seen_tasks(self):
        evaluation = dict(protocol_steps()["evaluation"], interval=100)
        for algorithm in ("vdn_1ff",):
            out, protocol = self.run_driver("baseline", algorithm=algorithm, evaluation=evaluation)
            rows = [json.loads(line) for line in (out / "evaluations.jsonl").read_text().splitlines()]
            for step in (100, 200, 260, 360, 460, 520):
                group = [r for r in rows if r.get("nominal_step") == step and r["label"] != "phase_start"]
                self.assertCountEqual([r["task"] for r in group], protocol["tasks"][:1 if step <= 260 else 2])
                self.assertEqual(len({r["t_env"] for r in group}), 1)
                self.assertTrue(all(r["training_seed"] == 2222 for r in group))

    def test_ft_and_igapr_sequences_complete(self):
        for method in ("baseline", "topk_preference"):
            out, protocol = self.run_driver(method)
            status = json.loads((out / "status.json").read_text())
            self.assertEqual(status["status"], "completed")
            retention = json.loads((out / "retention.json").read_text())
            self.assertEqual(len(retention["stages"]), 2)
            final = retention["stages"][-1]
            self.assertEqual(set(final["win_rates"]), {"5m_vs_6m", "13m"})
            self.assertEqual(final["n_agents"], 13)
            self.assertIn("acc_percent", final)
            self.assertIsNotNone(final["fwt_pp"])
            transitions = [json.loads(line) for line in (out / "transitions.jsonl").read_text().splitlines()]
            self.assertEqual([row["n_agents"] for row in transitions], [5, 13])
            self.assertEqual([row["n_actions"] for row in transitions], [19, 19])
            evaluations = [json.loads(line) for line in (out / "evaluations.jsonl").read_text().splitlines()]
            self.assertTrue(any(row["label"] == "stage_end" and row["task"] == "5m_vs_6m"
                                for row in evaluations))
            checkpoints = sorted((out / "models").glob("phase000*"))
            self.assertEqual(len(checkpoints), 2)
            self.assertTrue(all((checkpoint / "agent.th").is_file() for checkpoint in checkpoints))
            if method == "topk_preference":
                pool = th.load(out / "action_set_memory" / "phase0000" / "success.th")
                self.assertEqual(pool["task"], "5m_vs_6m")
                self.assertEqual(pool["layout"]["n_agents"], 5)
                self.assertTrue(pool["episodes"])
                self.assertTrue(all(episode["data"]["old_q_values"].shape
                                    == episode["data"]["avail_actions"].shape
                                    for episode in pool["episodes"]))
                updates = (out / "topk_preference_updates.jsonl").read_text().splitlines()
                self.assertTrue(updates)
                last = json.loads(updates[-1])
                self.assertEqual(last["historical_tasks"][0]["task"], "5m_vs_6m")
                self.assertGreater(last["historical_episode_count"], 0)

    def test_baseline_methods_across_different_rosters(self):
        for method in ("ewc", "mas", "agem", "er"):
            with self.subTest(method=method):
                options = ({"replay_on_switch": "er"} if method == "er" else
                           {"continual_method": validate_continual_method({"name": method})})
                out, protocol = self.run_driver("baseline", **options)
                self.assertEqual(json.loads((out / "status.json").read_text())["status"], "completed")
                if method == "er":
                    samples = [json.loads(row) for row in (out / "replay_samples.jsonl").read_text().splitlines()]
                    self.assertEqual(samples[-1]["sampled_task_episodes"], {"5m_vs_6m": 16, "13m": 16})
                else:
                    for checkpoint in (out / "models").iterdir():
                        self.assertTrue((checkpoint / "continual_method.th").is_file())
                    updates = [json.loads(row) for row in
                               (out / "continual_method_updates.jsonl").read_text().splitlines()]
                    if method == "agem":
                        self.assertTrue(any(row.get("agem_valid_reference_updates", 0) > 0
                                            for row in updates))
                    else:
                        self.assertTrue(any(row.get("cl_regularization_loss", 0) > 0
                                            for row in updates))

    def test_er_capped_history_across_different_rosters(self):
        out, _ = self.run_driver(
            "baseline",
            replay_on_switch="er",
            er_history_episodes_per_task=5,
        )
        self.assertEqual(json.loads((out / "status.json").read_text())["status"], "completed")
        transitions = [json.loads(row) for row in (out / "transitions.jsonl").read_text().splitlines()]
        self.assertEqual(transitions[-1]["replay_history_episodes_per_task"], 5)
        self.assertEqual(transitions[-1]["replay_task_episodes"], {"5m_vs_6m": 5})
        samples = [json.loads(row) for row in (out / "replay_samples.jsonl").read_text().splitlines()]
        self.assertEqual(samples[-1]["sampled_task_episodes"], {"5m_vs_6m": 16, "13m": 16})

    def test_independent_evaluation_uses_final_agent_on_every_roster(self):
        out, protocol = self.run_driver("baseline")
        protocol["final_evaluation"] = dict(seeds=[93101], episodes_per_seed=3, task_seed_stride=0)
        evaluation = out / "independent_final"
        evaluation.mkdir()
        with patch.dict(driver.base.environments, {"smac_sequence": FakeSMACSequenceEnv}):
            driver.evaluate_final(out, protocol, evaluation, episodes=3)
        result = json.loads((evaluation / "result.json").read_text())
        self.assertEqual(set(result["tasks"]), set(protocol["tasks"]))
        self.assertTrue(all(row["episodes"] == 3 for row in result["tasks"].values()))
        self.assertEqual({ep["seed"] for r in result["tasks"].values() for ep in r["outcomes"]}, {93101})
        self.assertIn("phase0001", result["checkpoint"])

    def test_main_igapr_refreshes_q_on_the_historical_roster(self):
        method = driver.IGAPR_METHOD
        protocol = protocol_steps()
        settings = dict(protocol["topk_preference"], margin=0.5)
        action_set = dict(protocol["action_set"], batch_episodes_per_task=8)
        initialize = driver.initialize_pool

        def initialize_with_lower_prior(pool, win_rate):
            return initialize(pool, 0.0 if pool["phase"] == 0 else win_rate)

        with patch.object(driver, "initialize_pool", side_effect=initialize_with_lower_prior):
            out, _ = self.run_driver(method, action_set=action_set, **{method: settings})
        updates = [json.loads(line) for line in
                   (out / f"{method}_updates.jsonl").read_text().splitlines()]
        self.assertTrue(any(row["task"] == "13m" and row["historical_episode_count"] > 0
                            for row in updates))
        gated = [json.loads(line) for line in (out / f"{method}_q_updates.jsonl").read_text().splitlines()]
        self.assertEqual(len(gated), 1)
        self.assertTrue(gated[0]["gate_passed"])
        self.assertEqual(gated[0]["task"], "5m_vs_6m")
        self.assertGreater(gated[0]["q_vectors_updated"], 0)
        pool = th.load(out / "action_set_memory" / "phase0000" / "success.th")
        self.assertEqual(pool["reference_q_phase"], 1)
        for episode in pool["episodes"]:
            q = episode["data"]["old_q_values"]
            self.assertEqual(q.shape[1], 5)
            self.assertEqual(q.shape, episode["original_q_values"].shape)
            self.assertFalse(th.equal(q, episode["original_q_values"]))

    def test_history_pool_from_a_five_agent_task_feeds_a_thirteen_agent_update(self):
        out, protocol = self.run_driver("topk_preference")
        updates = [json.loads(line) for line in
                   (out / "topk_preference_updates.jsonl").read_text().splitlines()]
        cross = [row for row in updates if row["task"] == "13m"
                 and any(item["task"] == "5m_vs_6m" for item in row["historical_tasks"])]
        self.assertTrue(cross, "IGAPR never sampled the 5-agent history while training 13m")
        self.assertTrue(all(item["decision_states"] > 0
                            for row in cross for item in row["historical_tasks"]))

    def test_qmix_mixers_er_and_pear_from_prefix(self):
        method = driver.IGAPR_METHOD
        validation = dict(version=2, seeds=[92101], episodes_per_seed=1, task_seed_stride=0, comparison="ge")
        base_action_set = dict(protocol_steps()["action_set"], batch_episodes_per_task=8,
                               episode_selection="td_top_return", td_return_window=100)
        pear_cfg = dict(protocol_steps()["topk_preference"], margin=0.5)
        for algorithm in ("qmix_padded", "qmix_attn", "qmix_population"):
            with self.subTest(algorithm=algorithm):
                opts = dict(algorithm=algorithm, architecture="padding", reference_validation=validation,
                            action_set=base_action_set)
                opts[method] = pear_cfg
                parent, _ = self.run_driver(method, prefix_only=True, save_prefix_replay=True, **opts)
                self.assertTrue((parent / "fork.th").is_file())
                self.assertTrue((parent / "prefix_replay.th").is_file())
                pear, _ = self.run_driver(method, fork_from=str(parent), **opts)
                self.assertEqual(json.loads((pear / "status.json").read_text())["status"], "completed")
                er, _ = self.run_driver("baseline", algorithm=algorithm, architecture="padding",
                                        fork_from=str(parent), replay_on_switch="er")
                self.assertEqual(json.loads((er / "status.json").read_text())["status"], "completed")
                self.assertIn("5m_vs_6m", (er / "replay_samples.jsonl").read_text())

    def test_qmix_macpro_attn_er_uses_mixer_for_historical_replay(self):
        class FakeNativeMarinesEnv(FakeSMACSequenceEnv):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.state_dim = (4 * self.n_agents + 3 * self.n_enemies
                                  + self.n_agents * self.n_actions)

        method = driver.IGAPR_METHOD
        validation = dict(version=2, seeds=[92101], episodes_per_seed=1, task_seed_stride=0, comparison="ge")
        base_action_set = dict(protocol_steps()["action_set"], batch_episodes_per_task=8,
                               episode_selection="td_top_return", td_return_window=100)
        pear_cfg = dict(protocol_steps()["topk_preference"], margin=0.5)
        opts = dict(algorithm="qmix_macpro_attn", architecture="padding", reference_validation=validation,
                    action_set=base_action_set)
        opts[method] = pear_cfg

        previous = driver.base.environments["smac_sequence"]
        driver.base.environments["smac_sequence"] = FakeNativeMarinesEnv
        try:
            with patch.dict(os.environ, {"SC2PATH": str(ROOT / "runtime/StarCraftII")}):
                tmp = Path(tempfile.mkdtemp())
                self.addCleanup(shutil.rmtree, tmp, True)
                parent = tmp / "prefix"
                parent.mkdir()
                driver.train_sequence(dict(protocol_steps(), method=method, prefix_only=True,
                                           save_prefix_replay=True, **opts), 2222, parent)
                self.assertTrue((parent / "fork.th").is_file())
                self.assertTrue((parent / "prefix_replay.th").is_file())

                # Spy on td_loss_terms to confirm QMixerMACPro is passed (not VDN sum)
                # and receives non-zero historical replay gradients.
                seen_mixers = []
                mixer_grad_nonzero = []
                import smac_sequence_replay as replay_mod
                original_td_terms = replay_mod.td_loss_terms

                def spy_td_loss_terms(mac, target_mac, batch, args, *, mixers=None):
                    seen_mixers.append(mixers)
                    error, transitions = original_td_terms(mac, target_mac, batch, args, mixers=mixers)
                    if mixers is not None:
                        grads = th.autograd.grad(error, list(mixers[0].parameters()),
                                                 retain_graph=True, allow_unused=True)
                        mixer_grad_nonzero.append(
                            any(g is not None and float(g.abs().sum().item()) > 0.0 for g in grads)
                        )
                    return error, transitions

                er = tmp / "er"
                er.mkdir()
                with patch.object(replay_mod, "td_loss_terms", side_effect=spy_td_loss_terms):
                    driver.train_sequence(dict(protocol_steps(), method="baseline",
                                               algorithm="qmix_macpro_attn", architecture="padding",
                                               fork_from=str(parent), replay_on_switch="er"), 2222, er)
                self.assertEqual(json.loads((er / "status.json").read_text())["status"], "completed")
                self.assertTrue(seen_mixers, "ER never evaluated historical replay terms")
                self.assertTrue(all(m is not None for m in seen_mixers),
                                "qmix_macpro_attn ER fell back to VDN (mixers=None)")
                self.assertTrue(any(mixer_grad_nonzero),
                                "QMixerMACPro received zero gradients from historical ER replay")
        finally:
            driver.base.environments["smac_sequence"] = previous


if __name__ == "__main__":
    unittest.main()
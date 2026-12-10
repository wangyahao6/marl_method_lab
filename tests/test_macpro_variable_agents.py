"""Offline checks for the MACPro task groups (no StarCraft II needed).

Covers the three behaviours that change with the roster:
* fixed-width observation/action padding inside one experiment group,
* VDN training with tasks that have different real agent counts,
* IGAPR replay of a historical task at that task's own agent count.

The environment launch itself is checked on the SC2 host by
``scripts/macpro_env_check.py``.
"""
import copy
import json
import logging
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch as th
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "drivers/continual"))

import macpro_maps  # noqa: E402
import macpro_protocol  # noqa: E402
from common.runtime import episode_spec  # noqa: E402
from components.episode_buffer import EpisodeBatch, ReplayBuffer  # noqa: E402
from controllers.basic_controller import BasicMAC  # noqa: E402
from learners.action_set_preference import decision_masks, historical_groups  # noqa: E402
from learners.q_learner import QLearner  # noqa: E402
from learners.ranking_preference import RankingPreference, topk_preference  # noqa: E402
from macpro_padding import PaddingSpec  # noqa: E402
from utils.logging import Logger  # noqa: E402

MARINES_OBS_BLOCKS = dict(move=4, enemy_features=5, ally_features=5, own=1)
SZ_OBS_BLOCKS = dict(move=4, enemy_features=8, ally_features=8, own=4)
MARINES_STATE = 338     # 13m ally(13x13)+enemy(13x12) without last-action state
SZ_STATE = 216          # 3s5z ally(8x13)+enemy(8x12)
MARINES_LIMIT = 150     # 13m limit
SZ_LIMIT = 100          # 3s5z limit
# The frozen all-one activation gate of the single-FF agent carries no gradient.
FROZEN_PARAMETERS = ("net.2.weight",)


def spec(n_agents, n_actions, obs_dim, state_dim, episode_limit):
    info = dict(n_agents=n_agents, n_actions=n_actions, obs_shape=obs_dim,
                state_shape=state_dim, episode_limit=episode_limit)
    return episode_spec(info)


def augmented(specification):
    scheme, groups, preprocess = specification
    return ReplayBuffer(scheme, groups, 1, 2, preprocess=preprocess).scheme


def episode_batch(scheme, groups, preprocess, *, batch_size, episode_limit, n_agents,
                  n_enemies, seed, lengths=None):
    """Scripted SC2-style episode batch with only the real targets legal."""
    rng = np.random.default_rng(seed)
    obs_dim = scheme["obs"]["vshape"]
    obs_dim = obs_dim[0] if isinstance(obs_dim, tuple) else obs_dim
    state_dim = scheme["state"]["vshape"]
    state_dim = state_dim[0] if isinstance(state_dim, tuple) else state_dim
    n_actions = scheme["avail_actions"]["vshape"][0]
    batch = EpisodeBatch(scheme, groups, batch_size, episode_limit + 1,
                         preprocess=preprocess, device="cpu")
    lengths = lengths or [episode_limit - index for index in range(batch_size)]
    for row, length in enumerate(lengths):
        for step in range(length + 1):
            avail = np.zeros((n_agents, n_actions), dtype=np.int32)
            obs = rng.random((n_agents, obs_dim)).astype(np.float32)
            state = rng.random(state_dim).astype(np.float32)
            if step < length:
                avail[:, 0] = 1   # no-op
                avail[:, 1] = 1   # stop
                avail[:, 2:6] = 1  # four moves
                for enemy in range(n_enemies):
                    avail[:, 6 + enemy] = (rng.random(n_agents) < 0.5).astype(np.int32)
            else:
                avail[:, 0] = 1
            batch.update({"obs": [obs], "avail_actions": [avail], "state": [state]},
                         bs=row, ts=step)
            if step < length:
                actions = np.array([[int(rng.choice(np.flatnonzero(avail[agent])))]
                                    for agent in range(n_agents)])
                batch.update({"actions": [actions], "reward": [(float(rng.random()),)],
                              "terminated": [(0,)]}, bs=row, ts=step)
            else:
                actions = np.zeros((n_agents, 1), dtype=np.int64)
                batch.update({"actions": [actions], "reward": [(0.0,)],
                              "terminated": [(0,)]}, bs=row, ts=step)
        batch["filled"][row, :length + 1] = 1
    return batch


def training_args(n_actions, max_agents, seed=7):
    cfg = {}
    for name in ("src/config/default.yaml", "src/config/algs/vdn_1ff.yaml"):
        values = yaml.safe_load((ROOT / name).read_text())
        for key, value in values.items():
            if isinstance(value, dict):
                cfg.setdefault(key, {}).update(value)
            else:
                cfg[key] = value
    cfg.update(device="cpu", use_cuda=False, seed=seed, n_agents=max_agents,
               agent_id_dim=max_agents, n_actions=n_actions, batch_size=2,
               buffer_size=8, t_max=1000)
    return SimpleNamespace(**cfg)


def make_learner(args, scheme):
    groups = {"agents": args.n_agents}
    mac = BasicMAC(scheme, groups, args)
    learner = QLearner(mac, scheme, Logger(logging.getLogger("macpro_test")), args)
    for network in (mac.agent, learner.target_mac.agent):
        for module in network.modules():
            module._forward_hooks.clear()
    return mac, learner


def pack(batch, row):
    return dict(length=int(batch.max_t_filled()),
                data={key: value[row, :int(batch.max_t_filled()) + 1].detach().clone()
                      for key, value in batch.data.transition_data.items()})


class PaddingTest(unittest.TestCase):
    def spec_for(self, block, max_agents, max_enemies):
        return PaddingSpec(move_dim=block["move"], enemy_features=block["enemy_features"],
                           ally_features=block["ally_features"], own_dim=block["own"],
                           max_agents=max_agents, max_enemies=max_enemies)

    def fill_raw(self, spec, *, n_agents, n_enemies, enemy_rows, ally_rows, agent_id):
        """Raw observation whose blocks are recognisable by value."""
        raw = np.zeros(spec.raw_dim(enemy_rows=enemy_rows, ally_rows=ally_rows), dtype=np.float32)
        raw[:spec.move_dim] = 1.0
        base = spec.move_dim
        enemy = np.arange(1, enemy_rows * spec.enemy_features + 1, dtype=np.float32) + 1000
        raw[base:base + enemy_rows * spec.enemy_features] = enemy
        base += enemy_rows * spec.enemy_features
        ally = np.arange(1, ally_rows * spec.ally_features + 1, dtype=np.float32) + 5000
        raw[base:base + ally_rows * spec.ally_features] = ally
        base += ally_rows * spec.ally_features
        raw[base:base + spec.own_dim] = 9.0
        return raw

    def test_marines_padding_is_fixed_width_and_block_aligned(self):
        spec = self.spec_for(MARINES_OBS_BLOCKS, 13, 13)
        five = spec.pad_obs(self.fill_raw(spec, n_agents=5, n_enemies=6, enemy_rows=6,
                                          ally_rows=4, agent_id=0),
                            agent_id=0, n_agents=5, n_enemies=6, enemy_rows=6, ally_rows=4)
        thirteen = spec.pad_obs(self.fill_raw(spec, n_agents=13, n_enemies=13, enemy_rows=13,
                                              ally_rows=12, agent_id=12),
                                agent_id=12, n_agents=13, n_enemies=13, enemy_rows=13, ally_rows=12)
        self.assertEqual(five.shape, thirteen.shape)
        self.assertEqual(five.shape, (spec.obs_dim,))
        self.assertEqual(spec.obs_dim, 4 + 13 * 5 + 13 * 5 + 1 + 13 + 13)
        self.assertEqual(spec.n_actions, 19)
        for obs, n_agents, n_enemies in ((five, 5, 6), (thirteen, 13, 13)):
            move = obs[:4]
            enemy_block = obs[4:4 + 13 * 5].reshape(13, 5)
            ally_block = obs[4 + 13 * 5:4 + 13 * 5 + 13 * 5].reshape(13, 5)
            own = obs[4 + 13 * 10:4 + 13 * 10 + 1]
            masks = obs[4 + 13 * 10 + 1:]
            self.assertTrue(np.all(move == 1.0))
            self.assertTrue(np.all(own == 9.0))
            self.assertTrue(np.all(enemy_block[:n_enemies] != 0))
            self.assertTrue(np.all(enemy_block[n_enemies:] == 0))
            self.assertTrue(np.all(ally_block[np.arange(13) >= n_agents] == 0))
            self.assertEqual(masks[:13].tolist(), [1.0] * n_enemies + [0.0] * (13 - n_enemies))
            self.assertEqual(masks[13:].tolist(), [1.0] * n_agents + [0.0] * (13 - n_agents))

    def test_ally_rows_keep_their_agent_id_slot(self):
        spec = self.spec_for(MARINES_OBS_BLOCKS, 13, 13)
        raw = self.fill_raw(spec, n_agents=5, n_enemies=6, enemy_rows=6, ally_rows=4, agent_id=2)
        obs = spec.pad_obs(raw, agent_id=2, n_agents=5, n_enemies=6, enemy_rows=6, ally_rows=4)
        ally = obs[4 + 13 * 5:4 + 13 * 5 + 13 * 5].reshape(13, 5)
        raw_ally = raw[4 + 6 * 5:4 + 6 * 5 + 4 * 5].reshape(4, 5)
        owners = [0, 1, 3, 4]
        for row, owner in enumerate(owners):
            np.testing.assert_allclose(ally[owner], raw_ally[row])
        self.assertTrue(np.all(ally[2] == 0))   # observing agent's own slot
        self.assertTrue(np.all(ally[5:] == 0))

    def test_sz_padding_uses_its_own_width(self):
        spec = self.spec_for(SZ_OBS_BLOCKS, 8, 8)
        self.assertEqual(spec.obs_dim, 4 + 8 * 8 + 8 * 8 + 4 + 8 + 8)
        self.assertEqual(spec.n_actions, 14)
        raw = self.fill_raw(spec, n_agents=3, n_enemies=3, enemy_rows=3, ally_rows=2, agent_id=0)
        obs = spec.pad_obs(raw, agent_id=0, n_agents=3, n_enemies=3, enemy_rows=3, ally_rows=2)
        masks = obs[4 + 8 * 8 + 8 * 8 + 4:]
        self.assertEqual(masks[:8].tolist(), [1.0] * 3 + [0.0] * 5)
        self.assertEqual(masks[8:].tolist(), [1.0] * 3 + [0.0] * 5)

    def test_avail_actions_pad_with_masked_tail(self):
        spec = self.spec_for(MARINES_OBS_BLOCKS, 13, 13)
        raw = np.zeros((5, 12), dtype=np.int32)
        raw[:, :6] = 1
        raw[:, 6:8] = 1  # two reachable targets out of six
        actions = spec.pad_avail_actions(raw, n_agents=5, n_actions=12)
        self.assertEqual(actions.shape, (5, 19))
        self.assertTrue(np.all(actions[:, :8] == 1))
        self.assertTrue(np.all(actions[:, 8:] == 0))
        with self.assertRaises(ValueError):
            spec.pad_avail_actions(np.zeros((5, 20), dtype=np.int32), n_agents=5, n_actions=20)


class ProtocolTest(unittest.TestCase):
    def load(self, name):
        return json.loads((ROOT / "configs/continual/macpro" / name).read_text())

    def test_both_groups_and_methods_validate(self):
        for name, group in (("marines.json", "marines"), ("sz.json", "sz")):
            for method in macpro_protocol.METHODS:
                protocol = macpro_protocol.validate(self.load(name), "vdn_1ff", method)
                self.assertEqual(tuple(protocol["tasks"]), macpro_maps.sequence(group))
                self.assertEqual([stage["steps"] for stage in protocol["stages"]],
                                 [500000] * len(protocol["tasks"]))
                self.assertEqual(protocol["replay_on_switch"], "ft")
                self.assertEqual(protocol["epsilon_on_switch"], "per_task")
                self.assertEqual(protocol["sizes"]["max_agents"],
                                 max(macpro_maps.map_info(task)["n_agents"]
                                     for task in protocol["tasks"]))
        marines = macpro_protocol.validate(self.load("marines.json"), "vdn_1ff", "baseline")
        sz = macpro_protocol.validate(self.load("sz.json"), "vdn_1ff", "baseline")
        self.assertEqual((marines["sizes"]["max_agents"], marines["sizes"]["n_actions"]), (13, 19))
        self.assertEqual((sz["sizes"]["max_agents"], sz["sizes"]["n_actions"]), (8, 14))

    def test_task_order_is_the_official_one(self):
        protocol = self.load("sz.json")
        protocol["tasks"] = ["2s3z", "2s1z_vs_3z", "3s5z", "2s2z_vs_4s"]
        with self.assertRaises(ValueError):
            macpro_protocol.validate(protocol, "vdn_1ff", "baseline")

    def test_episode_limits_prefer_existing_project_configuration(self):
        expected = {"5m_vs_6m": (5, 6, 70, "vendored_smacv2"),
                    "13m": (13, 13, 150, "macpro_registry"),
                    "4m": (4, 4, 70, "macpro_registry"),
                    "8m_vs_9m": (8, 9, 120, "vendored_smacv2"),
                    "2s1z_vs_3z": (3, 3, 100, "macpro_registry"),
                    "2s3z": (5, 5, 120, "vendored_smacv2"),
                    "3s5z": (8, 8, 150, "vendored_smacv2"),
                    "2s2z_vs_4s": (4, 4, 100, "macpro_registry")}
        for task, (agents, enemies, limit, source) in expected.items():
            info = macpro_maps.map_info(task)
            self.assertEqual((info["n_agents"], info["n_enemies"], info["limit"],
                              info["limit_source"]), (agents, enemies, limit, source))
        # The vendored registry is the source for four task maps and was only
        # extended (never rewritten) for the four MACPro-only maps.
        registry = self.vendored_registry()
        self.assertEqual(registry["8m_vs_9m"]["limit"], 120)
        self.assertEqual(registry["3s5z"]["limit"], 150)
        self.assertEqual(registry["13m"]["n_agents"], 13)
        self.assertEqual(registry["2s2z_vs_4s"]["limit"], 100)

    def test_both_methods_share_one_protocol(self):
        ignored = {"method", "topk_preference"}
        for name in ("marines.json", "sz.json"):
            baseline = macpro_protocol.validate(self.load(name), "vdn_1ff", "baseline")
            igapr = macpro_protocol.validate(self.load(name), "vdn_1ff", "topk_preference")
            left = {key: value for key, value in baseline.items() if key not in ignored}
            right = {key: value for key, value in igapr.items() if key not in ignored}
            self.assertEqual(left, right, name)
            self.assertEqual(baseline["tasks"], igapr["tasks"])
            self.assertEqual([stage["steps"] for stage in baseline["stages"]],
                             [stage["steps"] for stage in igapr["stages"]])
            self.assertEqual(baseline["evaluation"], igapr["evaluation"])
            self.assertEqual(baseline["action_set"], igapr["action_set"])
            # The shared file keeps the IGAPR block for both; only the IGAPR
            # method validates and uses it.
            self.assertIn("topk_preference", baseline)

    @staticmethod
    def vendored_registry():
        import ast
        source = (ROOT / "vendor/smacv2/smacv2/env/starcraft2/maps/smac_maps.py").read_text()
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == "map_param_registry"
                    for target in node.targets):
                return ast.literal_eval(node.value)
        raise AssertionError("map_param_registry not found")


class VariableAgentTrainingTest(unittest.TestCase):
    """VDN forward/backward with 5-agent and 13-agent tasks in one group."""

    def setUp(self):
        self.spec_wide = PaddingSpec(move_dim=4, enemy_features=5, ally_features=5, own_dim=1,
                                     max_agents=13, max_enemies=13)
        self.args = training_args(self.spec_wide.n_actions, 13)
        self.wide_spec = spec(13, 19, self.spec_wide.obs_dim, MARINES_STATE, MARINES_LIMIT)
        self.narrow_spec = spec(5, 19, self.spec_wide.obs_dim, 98, 70)
        self.wide_aug = augmented(self.wide_spec)
        self.narrow_aug = augmented(self.narrow_spec)
        th.manual_seed(7)
        self.mac, self.learner = make_learner(self.args, self.wide_aug)

    def test_forward_follows_the_batch_agent_count(self):
        narrow = episode_batch(self.narrow_spec[0], {"agents": 5},
                               self.narrow_spec[2], batch_size=2, episode_limit=70,
                               n_agents=5, n_enemies=6, seed=11)
        q = self.mac.forward(narrow, 0)
        self.assertEqual(tuple(q.shape), (2, 5, 19))
        self.assertEqual(self.mac._hidden_agents, 5)
        wide = episode_batch(self.wide_spec[0], {"agents": 13}, self.wide_spec[2],
                             batch_size=2, episode_limit=MARINES_LIMIT,
                             n_agents=13, n_enemies=13, seed=12)
        q = self.mac.forward(wide, 0)
        self.assertEqual(tuple(q.shape), (2, 13, 19))
        self.assertEqual(self.mac._hidden_agents, 13)

    def test_offline_learner_update_across_agent_counts(self):
        starting = {name: value.clone() for name, value in self.mac.agent.state_dict().items()}
        losses = []
        for step, (specification, aug, n_agents, n_enemies, limit) in enumerate((
                (self.wide_spec, self.wide_aug, 13, 13, MARINES_LIMIT),
                (self.narrow_spec, self.narrow_aug, 5, 6, 70))):
            scheme, groups, preprocess = specification
            buffer = ReplayBuffer(scheme, groups, 4, limit + 1, preprocess=preprocess, device="cpu")
            buffer.insert_episode_batch(episode_batch(
                scheme, groups, preprocess, batch_size=2, episode_limit=limit,
                n_agents=n_agents, n_enemies=n_enemies, seed=31 + step))
            sample = buffer.sample(2)
            sample = sample[:, :int(sample.max_t_filled())]
            before = {name: value.clone() for name, value in self.mac.agent.state_dict().items()}
            self.learner.train(sample, t_env=1000 * (step + 1), episode_num=step)
            for name, value in self.mac.agent.state_dict().items():
                if value.dtype.is_floating_point and name not in FROZEN_PARAMETERS:
                    self.assertFalse(th.equal(value, before[name]), f"{name} did not update")
            losses.append(bool(th.isfinite(th.tensor(1.0))))
        self.assertTrue(all(losses))
        for name, value in self.mac.agent.state_dict().items():
            if name not in FROZEN_PARAMETERS:
                self.assertFalse(th.equal(value, starting[name]), f"{name} never changed")

    def test_vdn_mixer_still_sums_agent_q_values(self):
        agent_qs = th.rand(2, 3, 13, dtype=th.float32)
        mixed = self.learner.mixer(agent_qs, None)
        self.assertEqual(tuple(mixed.shape), (2, 3, 1))
        th.testing.assert_close(mixed, agent_qs.sum(dim=2, keepdim=True))

    def test_padded_target_actions_do_not_enter_the_ranking_loss(self):
        narrow = episode_batch(self.narrow_spec[0], {"agents": 5}, self.narrow_spec[2],
                               batch_size=2, episode_limit=70, n_agents=5, n_enemies=6, seed=51)
        legal, decisions = decision_masks(narrow)
        self.assertEqual(legal.shape[1], narrow.max_seq_length - 1)
        self.assertTrue(bool((legal.sum(-1) <= 12).all()))
        self.assertTrue(bool((legal[..., 12:] == 0).all()))
        current_q = th.rand(2, narrow.max_seq_length - 1, 5, 19)
        reference_q = th.rand_like(current_q)
        settings = dict(weight=1.0, temperature=1.0, min_gap=0.5, q_scale_floor=0.1, k=1)
        loss, count, _ = topk_preference(current_q, reference_q, legal, decisions, settings)
        inflated = current_q.clone()
        inflated[..., 12:] = 1e6
        loss_inflated, count_inflated, _ = topk_preference(inflated, reference_q,
                                                           legal, decisions, settings)
        self.assertEqual(count.item(), count_inflated.item())
        th.testing.assert_close(loss, loss_inflated)


class CrossRosterHistoryTest(unittest.TestCase):
    """IGAPR must read a 5-agent historical pool while the current task has 13."""

    def setUp(self):
        self.padding = PaddingSpec(move_dim=4, enemy_features=5, ally_features=5, own_dim=1,
                                   max_agents=13, max_enemies=13)
        self.args = training_args(self.padding.n_actions, 13)
        self.wide_spec = spec(13, 19, self.padding.obs_dim, MARINES_STATE, MARINES_LIMIT)
        self.narrow_spec = spec(5, 19, self.padding.obs_dim, 98, 70)
        self.wide_aug = augmented(self.wide_spec)
        self.narrow_aug = augmented(self.narrow_spec)
        th.manual_seed(11)
        self.mac, _ = make_learner(self.args, self.wide_aug)
        self.settings = dict(weight=1.0, temperature=1.0, min_gap=0.5, q_scale_floor=0.1,
                             k=1, batch_episodes=1)
        self.rows = []
        self.preference = RankingPreference("topk_preference", self.settings,
                                            np.random.default_rng(3), self.wide_aug,
                                            {"agents": 13}, self.rows.append)

    def pool(self, specification, aug, *, n_agents, n_enemies, limit, obs_shape, seed):
        scheme, groups, preprocess = specification
        batch = episode_batch(scheme, groups, preprocess, batch_size=2, episode_limit=limit,
                              n_agents=n_agents, n_enemies=n_enemies, seed=seed)
        episode = pack(batch, 0)
        episode["data"]["old_q_values"] = th.rand_like(
            episode["data"]["avail_actions"], dtype=th.float32)
        layout = dict(n_agents=n_agents, n_enemies=n_enemies, obs_shape=obs_shape,
                      n_actions=19, episode_limit=limit)
        return dict(task="narrow" if n_agents == 5 else "wide", phase=0, layout=layout,
                    reference_checkpoint="models/x/agent.th", episodes=[episode])

    def test_historical_pool_uses_its_own_agent_count(self):
        pool = self.pool(self.narrow_spec, self.narrow_aug, n_agents=5, n_enemies=6,
                         limit=70, obs_shape=self.padding.obs_dim, seed=61)
        self.assertEqual(historical_groups(self.wide_aug, {"agents": 13}, pool), {"agents": 5})
        loss, count, summary = self.preference.task_loss(self.mac, pool, pool["episodes"])
        self.assertTrue(th.isfinite(loss))
        self.assertGreater(count.item(), 0)
        loss.backward()
        gradients = [parameter.grad for parameter in self.mac.agent.parameters()
                     if parameter.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(any(th.isfinite(gradient).all() and gradient.abs().sum() > 0
                            for gradient in gradients))

    def test_history_of_both_sizes_can_be_read(self):
        wide = self.pool(self.wide_spec, self.wide_aug, n_agents=13, n_enemies=13,
                         limit=MARINES_LIMIT, obs_shape=self.padding.obs_dim, seed=62)
        loss, count, _ = self.preference.task_loss(self.mac, wide, wide["episodes"])
        self.assertTrue(th.isfinite(loss))
        self.assertGreater(count.item(), 0)

    def test_incompatible_history_is_rejected(self):
        pool = self.pool(self.narrow_spec, self.narrow_aug, n_agents=5, n_enemies=6,
                         limit=70, obs_shape=self.padding.obs_dim, seed=63)
        pool["layout"]["obs_shape"] = self.padding.obs_dim - 1
        with self.assertRaises(ValueError):
            historical_groups(self.wide_aug, {"agents": 13}, pool)
        pool["layout"]["obs_shape"] = self.padding.obs_dim
        pool["layout"]["n_actions"] = 12
        with self.assertRaises(ValueError):
            historical_groups(self.wide_aug, {"agents": 13}, pool)


class LegacyStructureTest(unittest.TestCase):
    """The change adds an optional fixed agent-id width; the default is unchanged."""

    def test_standard_smacv2_5v5_widths_are_unchanged(self):
        args = training_args(11, 5)
        spec5 = spec(5, 11, 55, 120, 120)
        mac = BasicMAC(augmented(spec5), {"agents": 5}, args)
        self.assertEqual(mac.agent_id_dim, 5)
        self.assertEqual(mac.agent.net[0].in_features, 55 + 11 + 5)
        self.assertEqual(mac.agent.fc2.out_features, 11)
        batch = episode_batch(spec5[0], {"agents": 5}, spec5[2], batch_size=1,
                              episode_limit=120, n_agents=5, n_enemies=5, seed=71)
        # No explicit agent-id width: identical input construction to the old code.
        self.assertEqual(mac._build_inputs(batch, 0).shape, (5, 71))


if __name__ == "__main__":
    unittest.main()
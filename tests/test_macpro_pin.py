import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from controllers.basic_controller import BasicMAC
from modules.mixers.qmix_macpro_attn import QMixerMACPro
from modules.agents.macpro_pin import PINAgent


class Batch(dict):
    batch_size = 2


class PINTest(unittest.TestCase):
    def test_ts4_rosters(self):
        for depth, minimal in ((1, False), (3, False), (3, True)):
            with self.subTest(depth=depth, minimal=minimal):
                self.check_ts4_rosters(depth, minimal)

    def check_ts4_rosters(self, depth, minimal=False):
        args = SimpleNamespace(agent="pin", n_agents=7, obs_agent_id=False, obs_last_action=True,
                               rnn_hidden_dim=64, pin_entity_width=9, pin_own_width=11,
                               pin_pre_gru_layers=depth, pin_minimal=minimal,
                               action_selector="epsilon_greedy", agent_output_type="q",
                               epsilon_start=1., epsilon_finish=.05, epsilon_anneal_time=50000,
                               macpro_ally_width=8, entity_embed_dim=64, attn_embed_dim=8,
                               mixing_embed_dim=32)
        mac = BasicMAC({"obs": {"vshape": 92}, "actions_onehot": {"vshape": (11,)}}, {}, args)
        mixer = QMixerMACPro(args)
        for n in (5, 7, 3, 7):
            batch = Batch(obs=torch.randn(2, 2, n, 11 + 9*(2*n-1)),
                          actions_onehot=torch.randn(2, 2, n, 6+n),
                          avail_actions=torch.ones(2, 2, n, 6+n))
            q = torch.stack([mac.forward(batch, t) for t in range(2)], 1)
            self.assertEqual(q.shape, (2, 2, n, 6+n))
            state = torch.randn(2, 2, n*(21+n))
            total = mixer(q.max(-1).values, state)
            grads = torch.autograd.grad(total.sum(), tuple(mac.parameters()))
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))


    def test_depth_ablation_changes_only_pre_gru(self):
        base = dict(rnn_hidden_dim=64, pin_entity_width=9, pin_own_width=11)
        legacy = PINAgent(None, SimpleNamespace(**base))
        full = PINAgent(None, SimpleNamespace(**base, pin_pre_gru_layers=3))
        slim = PINAgent(None, SimpleNamespace(**base, pin_pre_gru_layers=1))
        self.assertEqual(list(legacy.state_dict()), list(full.state_dict()))
        full.load_state_dict(legacy.state_dict())
        def other_shapes(agent):
            return {k: tuple(v.shape) for k, v in agent.state_dict().items()
                    if not k.startswith("feature_layer.fc.")}
        self.assertEqual(other_shapes(full), other_shapes(slim))
        self.assertEqual(sum(p.numel() for p in full.feature_layer.fc.parameters()), 295872)
        self.assertEqual(sum(p.numel() for p in slim.feature_layer.fc.parameters()), 37056)
        self.assertEqual(sum(p.numel() for p in full.parameters()) -
                         sum(p.numel() for p in slim.parameters()), 258816)
        with self.assertRaises(ValueError):
            PINAgent(None, SimpleNamespace(**base, pin_pre_gru_layers=2))

    def test_minimal_network_and_history_sensitive_entity_head(self):
        base = dict(rnn_hidden_dim=64, pin_entity_width=9, pin_own_width=11)
        legacy = PINAgent(None, SimpleNamespace(**base))
        explicit = PINAgent(None, SimpleNamespace(**base, pin_minimal=False))
        explicit.load_state_dict(legacy.state_dict())
        agent = PINAgent(None, SimpleNamespace(**base, pin_minimal=True))
        self.assertEqual(agent.feature_layer.rnn.input_size, 64)
        self.assertEqual(agent.feature_layer.rnn.hidden_size, 64)
        self.assertEqual(agent.init_hidden().shape, (1, 64))
        self.assertIsInstance(agent.head.wo_action_layer, torch.nn.Linear)
        self.assertEqual(agent.head.wo_action_layer.out_features, 6)
        self.assertEqual(sum(p.numel() for p in agent.feature_layer.fc.parameters()), 12352)
        self.assertLess(sum(p.numel() for p in agent.parameters()),
                        sum(p.numel() for p in legacy.parameters()))
        # Pair score ranking can depend on history, unlike a single affine head.
        with torch.no_grad():
            for p in agent.head.attack_action_layer.parameters():
                p.zero_()
            layer = agent.head.attack_action_layer[0]
            layer.weight[0, 0] = 1
            layer.weight[0, 64] = 1
            agent.head.attack_action_layer[2].weight[0, 0] = 1
            targets = torch.zeros(2, 1, 64)
            targets[0, 0, 0] = 1
            h = torch.zeros(1, 64)
            initial = agent.head(h, targets)[0, 6:]
            h[0, 0] = -2
            after = agent.head(h, targets)[0, 6:]
            self.assertNotEqual(float(initial[0] - initial[1]), float(after[0] - after[1]))

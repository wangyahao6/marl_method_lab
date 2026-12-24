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
        for depth in (1, 3):
            with self.subTest(depth=depth):
                self.check_ts4_rosters(depth)

    def check_ts4_rosters(self, depth):
        args = SimpleNamespace(agent="pin", n_agents=7, obs_agent_id=False, obs_last_action=True,
                               rnn_hidden_dim=64, pin_entity_width=9, pin_own_width=11,
                               pin_pre_gru_layers=depth,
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

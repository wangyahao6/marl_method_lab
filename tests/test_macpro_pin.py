import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from controllers.basic_controller import BasicMAC
from modules.mixers.qmix_macpro_attn import QMixerMACPro


class Batch(dict):
    batch_size = 2


class PINTest(unittest.TestCase):
    def test_ts4_rosters(self):
        args = SimpleNamespace(agent="pin", n_agents=7, obs_agent_id=False, obs_last_action=True,
                               rnn_hidden_dim=64, pin_entity_width=9, pin_own_width=11,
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

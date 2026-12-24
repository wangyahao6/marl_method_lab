"""Native state decomposition and official MACPro mixing invariants."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from modules.mixers.qmix import build_qmix_mixer, mix_q_values
from utils.algorithm_presets import load_algorithm_preset


class MACProStateTest(unittest.TestCase):
    def test_native_rosters(self):
        preset = load_algorithm_preset(ROOT, "qmix_macpro_attn")
        for width, teams in [(4, [(5, 6), (13, 13)]), (7, [(4, 4)]), (8, [(5, 7)])]:
            mixer = build_qmix_mixer(SimpleNamespace(**preset, macpro_ally_width=width))
            for n, e in teams:
                a = torch.randn(2, 4, n, width)
                b = torch.randn(2, 4, e, width - 1)
                last = torch.randn(2, 4, n, 6 + e)
                state = torch.cat([x.flatten(2) for x in (a, b, last)], -1)[:, 1:]
                allies, enemies = mixer.decompose_state(state, n)
                compact = torch.cat([a, last[..., :6], last[..., 6:].sum(-1, True)], -1)
                torch.testing.assert_close(allies, compact[:, 1:].movedim(2, 0))
                torch.testing.assert_close(enemies, b[:, 1:].movedim(2, 0))
                q = torch.randn(2, 3, n, requires_grad=True)
                total = mix_q_values(mixer, q, state)
                self.assertEqual(total.shape, (2, 3, 1))
                grad, = torch.autograd.grad(total.sum(), q)
                self.assertTrue((grad >= 0).all())
                # The official first-layer weights repeat the same context for every ally.
                torch.testing.assert_close(grad, grad[..., :1].expand_as(grad))

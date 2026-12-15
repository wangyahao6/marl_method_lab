import sys
import unittest
from pathlib import Path
import torch as th
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from learners.ranking_preference import topk_preference_truncated_softplus, topk_hinge_statistics


class GoodGapTest(unittest.TestCase):
    def test_boundary_and_pair_filter(self):
        ref = th.tensor([[.2, .1, .05, 0., 5.]])
        legal = ref < 5
        online = th.zeros_like(ref, requires_grad=True)
        settings = dict(k=1, good_gap=1., min_gap=1., q_scale_floor=.1, temperature=1., margin=.5)
        loss, count, summary = topk_preference_truncated_softplus(
            online, ref, legal, th.tensor([True]), settings)
        stats = topk_hinge_statistics(summary.tolist())
        self.assertEqual(stats['valid_pairs'], 3)
        self.assertEqual(stats['effective_k_histogram']['2'], 1)
        loss.backward()
        self.assertTrue(th.allclose(online.grad, th.tensor([[-2., -1., 1., 2., 0.]]) * (5/3)))

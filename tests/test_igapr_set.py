"""Tensor-only regression cases for the opt-in IGAPR-Set selector."""
import unittest

import torch as th

from learners.ranking_preference import (
    topk_pair_gap_values, topk_preference_truncated_softplus,
)


class SetPreferenceTests(unittest.TestCase):
    def setUp(self):
        # Floor 1 makes the raw differences equal to the normalized gaps.
        self.settings = dict(k=1, positive_gap=.25, min_gap=.5, margin=.5,
                             q_scale_floor=1., temperature=1.)
        self.old = th.tensor([[-.5, 0., -.125, -.25, -.75, 9.]])
        self.legal = th.tensor([[True, True, True, True, True, False]])
        self.valid = th.tensor([True])

    def test_substitution_keeps_both_negatives_and_excludes_boundary(self):
        q = th.tensor([[0., -.1, .125, 3., -.125, 8.]], requires_grad=True)
        args = (q, self.old, self.legal, self.valid, self.settings)
        current, reference, _ = topk_pair_gap_values(*args)
        th.testing.assert_close(current, th.tensor([.125, .25]))
        th.testing.assert_close(reference, th.tensor([.375, .625]))
        loss, count, summary = topk_preference_truncated_softplus(*args)
        self.assertEqual((count.item(), summary[2].item()), (1, 2))
        loss.backward()
        self.assertEqual(q.grad.sign().tolist(), [[1., 0., -1., 0., 1., 0.]])

    def test_no_negative_or_masked_decision(self):
        for old, valid in [(self.old * 0, self.valid), (self.old, ~self.valid)]:
            loss, count, _ = topk_preference_truncated_softplus(
                self.old, old, self.legal, valid, self.settings)
            self.assertEqual((loss.item(), count.item()), (0., 0.))

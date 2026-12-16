"""Tensor-only and protocol validation tests for IGAPR-Set, Top-k cap, and hysteresis selector."""
import copy
import unittest

import torch as th

from action_set_protocol import validate
from learners.ranking_preference import (
    topk_pair_gap_values, topk_preference_truncated_softplus,
)


def _minimal_protocol(options):
    return {
        "tasks": {"A": {"ally": [5, 0, 0], "enemy": [5, 0, 0]}},
        "stages": [{"task": "A", "steps": 500000}],
        "phase_boundary": "cumulative",
        "epsilon_on_switch": "per_task",
        "evaluation": {
            "seeds": [91001, 91002],
            "episodes_per_seed": 16,
            "interval": 25000,
            "focus_seeds": [91101, 91102, 91103, 91104],
            "focus_episodes_per_seed": 32,
            "task_seed_stride": 100,
        },
        "replay_on_switch": "ft",
        "action_set": {
            "weight": 1.0,
            "margin": 0.0,
            "batch_episodes": 8,
            "success_episodes": 100,
            "seed_offsets": [301001, 302001, 303001, 304001],
            "attempts_per_seed": 125,
            "delta_candidates_by_task": {},
            "second_gap_quantile": 0.5,
            "probe_episodes_per_seed": 0,
            "delta_by_task": {},
        },
        "tkpr_cpr_simple_truncated_softplus": dict(options),
    }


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

    def test_top2_cap_excludes_third_best_action(self):
        old = th.tensor([[0., -.10, -.20, -.60]])
        legal = th.tensor([[True, True, True, True]])
        valid = th.tensor([True])
        q = th.tensor([[0., .05, .90, -.50]], requires_grad=True)
        settings = dict(k=1, positive_gap=.25, positive_top_k=2, min_gap=.5,
                        margin=.5, q_scale_floor=1., temperature=1.)
        current, reference, _ = topk_pair_gap_values(q, old, legal, valid, settings)
        # Action 2 has gap=0.20 < 0.25 and highest current_q, but Top-2 cap keeps only actions 0 and 1;
        # between 0 and 1, max current_q selects action 1 vs bad action 3.
        th.testing.assert_close(current, th.tensor([.55]))
        th.testing.assert_close(reference, th.tensor([.50]))
        loss, count, _ = topk_preference_truncated_softplus(q, old, legal, valid, settings)
        self.assertEqual((loss.item(), count.item()), (0., 1))

    def test_hysteresis_retains_top1_on_small_perturbation_and_switches_on_large(self):
        old = th.tensor([[0., -.20, -.60]])
        legal = th.tensor([[True, True, True]])
        valid = th.tensor([True])
        settings = dict(k=1, positive_gap=.25, positive_top_k=2, positive_selector="hysteresis",
                        min_gap=.5, margin=.5, q_scale_floor=1., temperature=1.)

        # Case A: a1 leads a0 by 0.10 < gap(a1)=0.20 -> keep historical Top-1 (a0).
        q_small = th.tensor([[0.0, 0.10, -0.35]], requires_grad=True)
        current, reference, _ = topk_pair_gap_values(q_small, old, legal, valid, settings)
        th.testing.assert_close(current, th.tensor([.35]))
        th.testing.assert_close(reference, th.tensor([.60]))
        loss_a, count_a, _ = topk_preference_truncated_softplus(q_small, old, legal, valid, settings)
        self.assertEqual(count_a.item(), 1)
        loss_a.backward()
        self.assertEqual(q_small.grad.sign().tolist(), [[-1., 0., 1.]])

        # Case B: a1 leads a0 by 0.30 > gap(a1)=0.20 -> switch to a1.
        q_large = th.tensor([[0.0, 0.30, -0.35]], requires_grad=True)
        current_b, reference_b, _ = topk_pair_gap_values(q_large, old, legal, valid, settings)
        th.testing.assert_close(current_b, th.tensor([.65]))
        th.testing.assert_close(reference_b, th.tensor([.40]))
        loss_b, count_b, _ = topk_preference_truncated_softplus(q_large, old, legal, valid, settings)
        self.assertEqual((loss_b.item(), count_b.item()), (0., 1))

    def test_loss_sandwich_inequality_and_scale_normalization(self):
        # Non-unit scale verifies current_q / scale - gap uses normalized scale.
        old = th.tensor([[0., -0.40, -1.50]])
        legal = th.tensor([[True, True, True]])
        valid = th.tensor([True])
        q = th.tensor([[0., 0.30, -0.60]])
        base = dict(k=1, min_gap=.5, margin=.5, q_scale_floor=.1, temperature=1.)
        loss_top1, _, _ = topk_preference_truncated_softplus(q, old, legal, valid, base)
        loss_set_max, _, _ = topk_preference_truncated_softplus(
            q, old, legal, valid, dict(base, positive_gap=.25, positive_top_k=2, positive_selector="max"))
        loss_hyst, _, _ = topk_preference_truncated_softplus(
            q, old, legal, valid, dict(base, positive_gap=.25, positive_top_k=2, positive_selector="hysteresis"))
        self.assertLessEqual(loss_set_max.item(), loss_hyst.item())
        self.assertLessEqual(loss_hyst.item(), loss_top1.item())

    def test_no_negative_or_masked_decision(self):
        for old, valid in [(self.old * 0, self.valid), (self.old, ~self.valid)]:
            loss, count, _ = topk_preference_truncated_softplus(
                self.old, old, self.legal, valid, self.settings)
            self.assertEqual((loss.item(), count.item()), (0., 0.))

    def test_protocol_validation(self):
        ok = _minimal_protocol(dict(k=1, weight=1.0, temperature=1.0, min_gap=0.5,
                                    positive_gap=0.25, positive_top_k=2,
                                    positive_selector="hysteresis", q_scale_floor=0.1, margin=0.5))
        validate(copy.deepcopy(ok), "vdn_1ff", "tkpr_cpr_simple_truncated_softplus")

        for bad_opts in [
            dict(k=1, weight=1.0, temperature=1.0, min_gap=0.5, positive_top_k=2, q_scale_floor=0.1, margin=0.5),
            dict(k=1, weight=1.0, temperature=1.0, min_gap=0.5, positive_selector="hysteresis", q_scale_floor=0.1, margin=0.5),
            dict(k=1, weight=1.0, temperature=1.0, min_gap=0.5, positive_gap=0.25, positive_selector="bad", q_scale_floor=0.1, margin=0.5),
            dict(k=1, weight=1.0, temperature=1.0, min_gap=0.5, positive_gap=0.25, positive_top_k=0, q_scale_floor=0.1, margin=0.5),
            dict(k=1, weight=1.0, temperature=1.0, min_gap=0.5, positive_gap=0.6, q_scale_floor=0.1, margin=0.5),
        ]:
            with self.assertRaises(ValueError):
                validate(_minimal_protocol(bad_opts), "vdn_1ff", "tkpr_cpr_simple_truncated_softplus")

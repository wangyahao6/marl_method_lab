"""Native Pair/reduction equivalence and exact requested Hinge formula."""
import json
from pathlib import Path
import unittest

import torch as th

from action_set_protocol import validate
from learners.ranking_preference import (topk_preference,topk_preference_hinge,topk_preference_truncated_softplus,topk_statistics,
                                         topk_hinge_statistics,reference_order,full_rank_pairs,_topk_actions,
                                         topk_pair_gap_values)

ROOT=Path(__file__).resolve().parents[1]
SETTINGS=dict(k=1,weight=1.,temperature=1.,min_gap=.5,q_scale_floor=.1,margin=.5)


class HingeTest(unittest.TestCase):
    def test_truncated_softplus_matches_active_gradient_and_keeps_pair_denominator(self):
        reference = th.tensor([[2., 0., 0., 0.]], dtype=th.float64)
        legal = th.ones_like(reference, dtype=th.bool)
        decisions = th.tensor([True])
        _, scale, _, _ = reference_order(reference, legal, .1)
        for temperature in (1., 2.):
            settings = dict(SETTINGS, temperature=temperature)
            q = (th.tensor([[0., -.25, -.5, -1.]], dtype=reference.dtype) * scale).requires_grad_()
            loss, count, summary = topk_preference_truncated_softplus(q, reference, legal, decisions, settings)
            gap = q.new_tensor(.25 / temperature)
            expected_loss = (th.nn.functional.softplus(-gap)
                             - th.nn.functional.softplus(q.new_tensor(-.5 / temperature))) / 3
            th.testing.assert_close(loss, expected_loss)
            soft_loss, _, _ = topk_preference(q, reference, legal, decisions, settings)
            soft_grad = th.autograd.grad(soft_loss, q)[0]
            grad = th.autograd.grad(loss, q)[0]
            th.testing.assert_close(grad[0, 1], soft_grad[0, 1])
            th.testing.assert_close(grad[0, 0], -soft_grad[0, 1])
            th.testing.assert_close(grad[0, 2:], th.zeros_like(grad[0, 2:]))
            self.assertEqual(int(count), 1)
            stats = topk_hinge_statistics(summary)
            self.assertEqual(stats["valid_pairs"], 3)
            self.assertEqual(stats["margin_reached_pairs"], 2)

    def test_proportional_margin_with_and_without_cap(self):
        reference = th.tensor([[.12, .06, .03, 0.]], dtype=th.float64)
        legal = th.ones_like(reference, dtype=th.bool)
        decisions = th.tensor([True])
        settings = dict(SETTINGS, margin_mode="proportional", margin_ratio=0.5)
        for rule, targets, active in (
            (settings, [.3, .45, .6], [0., 1., 1.]),
            (dict(settings, margin_cap=.5), [.3, .45, .5], [0., 1., 0.]),
        ):
            current = reference.new_tensor([[0., -.031, -.043, -.055]]).requires_grad_()
            loss, _, summary = topk_preference_truncated_softplus(current, reference, legal, decisions, rule)
            gaps = reference.new_tensor([.31, .43, .55])
            softplus = th.nn.functional.softplus
            per_pair = (softplus(-gaps) - softplus(-reference.new_tensor(targets))).clamp_min(0)
            th.testing.assert_close(loss, per_pair.mean())
            gradient, = th.autograd.grad(loss, current)
            th.testing.assert_close((gradient[0, 1:] != 0).double(), reference.new_tensor(active))
            stats = topk_hinge_statistics(summary)
            self.assertEqual(stats["valid_pairs"], 3)
            self.assertEqual(stats["margin_reached_pairs"], 3 - sum(active))
            fresh = reference.clone().requires_grad_()
            fresh_loss, _, _ = topk_preference_truncated_softplus(fresh, reference, legal, decisions, rule)
            self.assertEqual(fresh_loss.item(), 0.)
            self.assertEqual(th.autograd.grad(fresh_loss, fresh)[0].count_nonzero().item(), 0)

    def test_exact_reference_gap_uses_each_pair_cutoff_and_all_eligible_pairs(self):
        reference = th.tensor([[.12, .06, .03, 0., .11]], dtype=th.float64, requires_grad=True)
        current = th.tensor([[0., -.061, -.089, -.121, -.005]], dtype=th.float64, requires_grad=True)
        legal = th.ones_like(reference, dtype=th.bool)
        decisions = th.tensor([True])
        settings = dict(SETTINGS, margin_mode="exact_reference_gap", margin=0.01)
        gaps, reference_gaps, _ = topk_pair_gap_values(current, reference, legal, decisions, settings)
        th.testing.assert_close(reference_gaps, current.new_tensor([.6, .9, 1.2]))
        loss, count, summary = topk_preference_truncated_softplus(current, reference, legal, decisions, settings)
        expected = (th.nn.functional.softplus(-gaps[1]) - th.nn.functional.softplus(-reference_gaps[1])) / 3
        th.testing.assert_close(loss, expected)
        gradient, reference_gradient = th.autograd.grad(loss, (current, reference), allow_unused=True)
        softplus_loss, _, _ = topk_preference(current, reference, legal, decisions, settings)
        softplus_gradient, = th.autograd.grad(softplus_loss, current)
        th.testing.assert_close(gradient[0, 2], softplus_gradient[0, 2])
        th.testing.assert_close(gradient[0, [1, 3, 4]], current.new_zeros(3))
        self.assertIsNone(reference_gradient)
        self.assertEqual(int(count), 1)
        stats = topk_hinge_statistics(summary)
        self.assertEqual(stats["valid_pairs"], 3)
        self.assertEqual(stats["margin_reached_pairs"], 2)
        self.assertAlmostEqual(stats["target_margin"].item(), .9)

    def test_exact_reference_gap_reached_on_float32_refresh(self):
        reference = th.randn(128, 7, generator=th.Generator().manual_seed(2222)) + 2
        current = reference.clone().requires_grad_()
        legal = th.ones_like(reference, dtype=th.bool)
        decisions = th.ones(len(reference), dtype=th.bool)
        settings = dict(SETTINGS, margin_mode="exact_reference_gap")
        loss, _, summary = topk_preference_truncated_softplus(current, reference, legal, decisions, settings)
        self.assertEqual(loss.item(), 0.)
        self.assertEqual(th.autograd.grad(loss, current)[0].count_nonzero().item(), 0)
        stats = topk_hinge_statistics(summary)
        self.assertGreater(stats["valid_pairs"], 0)
        self.assertEqual(stats["margin_reached_pairs"], stats["valid_pairs"])

    def test_formula_and_temperature_and_zero_gradient_after_margin(self):
        old=th.tensor([[2.,1.,0.]],dtype=th.float64);legal=th.ones_like(old,dtype=th.bool);decisions=th.tensor([True])
        _,scale,_,_=reference_order(old,legal,.1)
        for temperature in (1.,2.):
            q=(th.tensor([[0.,-.25,-1.]],dtype=th.float64)*scale).requires_grad_()
            loss,count,summary=topk_preference_hinge(q,old,legal,decisions,dict(SETTINGS,temperature=temperature))
            self.assertEqual(int(count),1);self.assertAlmostEqual(loss.item(),.125/temperature,places=10)
            grad=th.autograd.grad(loss,q)[0]
            th.testing.assert_close(grad,th.tensor([[-1.,1.,0.]],dtype=q.dtype)/(2*scale*temperature))
            stats=topk_hinge_statistics(summary)
            self.assertAlmostEqual(float(stats['pair_gap_current_mean']),.625)
            self.assertAlmostEqual(float(stats['pair_gap_current_median']),.625)
            self.assertAlmostEqual(float(stats['pair_gap_current_p90']),.925)
            self.assertAlmostEqual(float(stats['margin_reached_rate']),.5)
        q=(th.tensor([[0.,-2.,-3.]],dtype=th.float64)*scale).requires_grad_()
        loss,_,_=topk_preference_hinge(q,old,legal,decisions,SETTINGS)
        self.assertEqual(loss.item(),0.);self.assertTrue((th.autograd.grad(loss,q)[0]==0).all())
        q=(th.tensor([[0.,.25,-1.]],dtype=th.float64)*scale).requires_grad_()
        loss,_,_=topk_preference_hinge(q,old,legal,decisions,SETTINGS)
        self.assertAlmostEqual(loss.item(),.375)

    def test_same_pairs_states_masks_and_original_softplus_unchanged(self):
        old=th.tensor([[2.,2.,0.,99.],[2.,1.,0.,99.],[2.,1.,0.,99.],[2.,1.,0.,99.]])
        q=th.tensor([[.5,.2,0.,100.]]*4,requires_grad=True)
        legal=th.tensor([[True,True,True,False]]*3+[[True,False,False,False]])
        decisions=th.tensor([True,True,False,True])
        soft=topk_preference(q,old,legal,decisions,SETTINGS)
        hinge=topk_preference_hinge(q,old,legal,decisions,SETTINGS)
        a=topk_statistics(soft[2]);b=topk_hinge_statistics(hinge[2])
        for key in ('valid_states','valid_pairs','decision_states','top1_states','top1_flips'):self.assertEqual(a[key],b[key])
        self.assertEqual(b['valid_pairs'],3) # old tie excluded, illegal/dead/nondecision excluded.
        th.testing.assert_close(topk_preference(q,old,legal,decisions,SETTINGS)[0],soft[0])

    def test_configuration_only_changes_method_and_margin(self):
        for seed in (2222,3535):
            base=json.loads((ROOT/f'configs/continual/action_preference/ts5/own_policy/tkpr_cpr_simple_seed{seed}.json').read_text())
            for tag,margin in (('m025',.25),('m05',.5),('m1',1.)):
                raw=json.loads((ROOT/f'configs/continual/action_preference/ts5/cpr_simple_hinge/{tag}_seed{seed}.json').read_text())
                effective=validate(raw,'vdn_1ff','tkpr_cpr_simple_hinge')
                self.assertEqual(effective['tkpr_cpr_simple_hinge']['margin'],margin)
                a=dict(base);b=dict(raw);a.pop('id');b.pop('id')
                expected=a.pop('tkpr_cpr_simple');new=dict(b.pop('tkpr_cpr_simple_hinge'));self.assertEqual(new.pop('margin'),margin)
                self.assertEqual(expected,new);self.assertEqual(a,b)


if __name__=='__main__':unittest.main()

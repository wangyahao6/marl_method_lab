"""Unit tests for gap_selection modes, init_agent_* protocol validation, and unified prefix fingerprint."""
import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch as th

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'drivers' / 'continual'))

from action_set_protocol import validate  # noqa: E402
from common.prefix_spec import fingerprint, first_stage, implementation  # noqa: E402
from learners.ranking_preference import (  # noqa: E402
    _select_topk_gap_pairs,
    full_rank_pairs,
    reference_order,
    topk_hinge_statistics,
    topk_preference_truncated_softplus,
)

BASE_SETTINGS = dict(k=1, weight=1.0, temperature=1.0, min_gap=0.5, q_scale_floor=0.1, margin=0.5)


class GapSelectionTest(unittest.TestCase):
    def _sample_inputs(self):
        # 2 episodes, 2 steps, 2 agents, 5 actions with varied gaps above and below 0.5
        old = th.tensor([
            [[[3.0, 2.7, 2.2, 0.5, 0.0],
              [2.5, 2.4, 2.3, 1.0, 0.1]],
             [[1.8, 1.6, 0.2, 0.1, 0.0],
              [2.0, 1.9, 1.8, 1.7, 1.6]]],
        ], dtype=th.float32)
        current = th.tensor([
            [[[0.1, 0.4, -0.2, -0.5, 0.3],
              [0.0, 0.2, 0.1, -0.1, 0.0]],
             [[0.2, 0.3, -0.4, 0.0, 0.1],
              [0.1, 0.1, 0.2, -0.1, 0.0]]],
        ], dtype=th.float32, requires_grad=True)
        legal = th.tensor([
            [[[True, True, True, True, False],
              [True, True, True, True, True]],
             [[True, True, True, False, False],
              [True, True, True, True, True]]],
        ])
        decisions = th.tensor([[[True, True], [True, True]]])
        return current, old, legal, decisions

    def test_default_matches_omitted_gap_selection_bitwise(self):
        c1, old, legal, decisions = self._sample_inputs()
        c2 = c1.detach().clone().requires_grad_()
        l1, n1, s1 = topk_preference_truncated_softplus(c1, old, legal, decisions, dict(BASE_SETTINGS))
        l2, n2, s2 = topk_preference_truncated_softplus(
            c2, old, legal, decisions, dict(BASE_SETTINGS, gap_selection='default')
        )
        g1, = th.autograd.grad(l1, c1)
        g2, = th.autograd.grad(l2, c2)
        self.assertTrue(th.equal(l1, l2))
        self.assertEqual(int(n1), int(n2))
        self.assertTrue(th.equal(s1, s2))
        self.assertTrue(th.equal(g1, g2))

    def test_matched_budget_counts_and_small_gap_monotonicity(self):
        _, old, legal, decisions = self._sample_inputs()
        old_norm, _, _, _ = reference_order(old, legal, BASE_SETTINGS['q_scale_floor'])
        old_gap, _, eligible, _ = full_rank_pairs(old_norm, legal, decisions, BASE_SETTINGS)

        large_mask, _ = _select_topk_gap_pairs(
            old_gap, old, legal, eligible, dict(BASE_SETTINGS, gap_selection='default')
        )
        small_mask, _ = _select_topk_gap_pairs(
            old_gap, old, legal, eligible, dict(BASE_SETTINGS, gap_selection='small_gap_matched')
        )
        rng = np.random.default_rng(2222)
        rand_mask, _ = _select_topk_gap_pairs(
            old_gap, old, legal, eligible, dict(BASE_SETTINGS, gap_selection='random_matched'), rng=rng
        )

        # Every decision step has identical pair count across default / random_matched / small_gap_matched
        self.assertTrue(th.equal(large_mask.sum((-2, -1)), small_mask.sum((-2, -1))))
        self.assertTrue(th.equal(large_mask.sum((-2, -1)), rand_mask.sum((-2, -1))))

        # small_gap_matched selected gaps <= unselected eligible top1 gaps per decision
        from learners.ranking_preference import _filter_topk_pairs
        elig_topk, _ = _filter_topk_pairs(old, legal, eligible, 1)
        self.assertTrue((small_mask & ~elig_topk).sum().item() == 0)
        self.assertTrue((rand_mask & ~elig_topk).sum().item() == 0)

        abs_gap = old_gap.abs()
        for b in range(old.shape[0]):
            for t in range(old.shape[1]):
                for a in range(old.shape[2]):
                    sel = small_mask[b, t, a]
                    unsel = elig_topk[b, t, a] & ~sel
                    if sel.any() and unsel.any():
                        self.assertLessEqual(
                            float(abs_gap[b, t, a][sel].max()),
                            float(abs_gap[b, t, a][unsel].min()) + 1e-6,
                        )

    def test_random_matched_reproducible_and_summary_uses_same_mask(self):
        c1, old, legal, decisions = self._sample_inputs()
        c2 = c1.detach().clone().requires_grad_()
        settings = dict(BASE_SETTINGS, gap_selection='random_matched')
        l1, n1, s1 = topk_preference_truncated_softplus(
            c1, old, legal, decisions, settings, rng=np.random.default_rng(1234)
        )
        l2, n2, s2 = topk_preference_truncated_softplus(
            c2, old, legal, decisions, settings, rng=np.random.default_rng(1234)
        )
        self.assertTrue(th.equal(l1, l2))
        self.assertTrue(th.equal(s1, s2))

        stats1 = topk_hinge_statistics(s1)
        # Check reference gap mean from small_gap_matched is <= default reference gap mean
        c3 = c1.detach().clone().requires_grad_()
        _, _, s_def = topk_preference_truncated_softplus(
            c3, old, legal, decisions, dict(BASE_SETTINGS, gap_selection='default')
        )
        c4 = c1.detach().clone().requires_grad_()
        _, _, s_small = topk_preference_truncated_softplus(
            c4, old, legal, decisions, dict(BASE_SETTINGS, gap_selection='small_gap_matched')
        )
        st_def = topk_hinge_statistics(s_def)
        st_small = topk_hinge_statistics(s_small)
        self.assertEqual(st_def['valid_pairs'], stats1['valid_pairs'])
        self.assertEqual(st_def['valid_pairs'], st_small['valid_pairs'])
        self.assertLess(float(st_small['pair_gap_reference_mean']), float(st_def['pair_gap_reference_mean']))

    def test_protocol_validation_and_unified_prefix_fingerprint(self):
        base = json.loads((ROOT / 'configs/continual/action_preference/ts5/cpr_simple_truncated_softplus/m05_shared_prefix.json').read_text())
        for mode in ('default', 'random_matched', 'small_gap_matched'):
            p = copy.deepcopy(base)
            p['tkpr_cpr_simple_truncated_softplus']['gap_selection'] = mode
            v = validate(p, 'vdn_1ff', 'tkpr_cpr_simple_truncated_softplus')
            self.assertEqual(v['tkpr_cpr_simple_truncated_softplus']['gap_selection'], mode)

        bad = copy.deepcopy(base)
        bad['tkpr_cpr_simple_truncated_softplus']['gap_selection'] = 'invalid'
        with self.assertRaises(ValueError):
            validate(bad, 'vdn_1ff', 'tkpr_cpr_simple_truncated_softplus')

        # init_agent_* validation
        b1 = copy.deepcopy(base)
        b1.pop('full_shared_prefix', None)
        b1['action_set'].pop('batch_episodes_per_task', None)
        b1['stages'] = [{'task': 'D', 'steps': 500000}]
        b1['init_agent_run_dir'] = '/tmp/nonexistent_run_for_dry_run_check'
        b1['init_agent_phase'] = 4
        v_b1 = validate(b1, 'vdn_1ff', 'baseline')
        self.assertEqual(v_b1['init_agent_phase'], 4)

        b1_bad = copy.deepcopy(b1)
        b1_bad['replay_on_switch'] = 'er'
        with self.assertRaises(ValueError):
            validate(b1_bad, 'vdn_1ff', 'baseline')

        # Verify Phase 1 and Phase 2 share identical first_stage fingerprint
        p1_raw = copy.deepcopy(base)
        p1_raw['stages'] = [{'task': st['task'], 'steps': 500000} for st in p1_raw['stages']]
        p1 = validate(p1_raw, 'vdn_1ff', 'tkpr_cpr_simple_truncated_softplus')
        p2 = copy.deepcopy(base)
        p2['action_set'].pop('batch_episodes_per_task', None)
        p2['tasks'] = {
            'A': {'ally': [5, 0, 0], 'enemy': [5, 0, 0]},
            'B': {'ally': [0, 5, 0], 'enemy': [0, 5, 0]},
            'D': {'ally': [2, 3, 0], 'enemy': [2, 3, 0]},
            'C': {'ally': [0, 0, 5], 'enemy': [0, 0, 5]},
        }
        p2['stages'] = [
            {'task': 'A', 'steps': 500000},
            {'task': 'B', 'steps': 500000},
            {'task': 'D', 'steps': 500000},
            {'task': 'C', 'steps': 500000},
        ]
        p2_ft = validate(copy.deepcopy(p2), 'vdn_1ff', 'baseline')
        p2_er = validate(dict(copy.deepcopy(p2), replay_on_switch='er'), 'vdn_1ff', 'baseline')

        sc2 = str(ROOT / 'runtime' / 'SMACv2StarCraftII')
        s1 = first_stage(ROOT, 'action-preference', p1, 2222, True)
        s1['implementation'] = implementation(ROOT, s1, sc2)
        s2 = first_stage(ROOT, 'action-preference', p2_ft, 2222, True)
        s2['implementation'] = implementation(ROOT, s2, sc2)
        s3 = first_stage(ROOT, 'action-preference', p2_er, 2222, True)
        s3['implementation'] = implementation(ROOT, s3, sc2)
        self.assertEqual(fingerprint(s1), fingerprint(s2))
        self.assertEqual(fingerprint(s1), fingerprint(s3))


if __name__ == '__main__':
    unittest.main()

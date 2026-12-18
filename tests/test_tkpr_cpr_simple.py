"""Strict gating, full-sequence Q replacement, and unchanged K1 replay semantics."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch as th

from test_tkpr_cpr import MAC,SCHEME,GROUPS,episode
from action_set_protocol import reference_validation_settings, validate
from drivers.continual.memory import History
from drivers.continual.memory.cpr_simple import initialize_pool, initialize_validation,update_pool
from learners.action_set_preference import batch_episodes,unroll
from learners.ranking_preference import RankingPreference,topk_preference

ROOT=Path(__file__).resolve().parents[1]


def pool():
    return initialize_pool(dict(task='A',phase=0,reference_checkpoint='phase0/agent.th',
                                episodes=[episode(2),episode(3)]),.5)


class SimpleTest(unittest.TestCase):
    def test_strict_gate_and_monotone_best_reference(self):
        memory=pool();mac=MAC();before=copy.deepcopy(memory)
        for rate in (.5,.4):
            with patch.object(mac,'forward',side_effect=AssertionError('gate failure must not evaluate')):
                result=update_pool(mac,memory,SCHEME,GROUPS,1,rate,'phase1')
            self.assertFalse(result['gate_passed']);self.assertEqual(memory['q_update_count'],0)
            for a,b in zip(before['episodes'],memory['episodes']):
                self.assertTrue(th.equal(a['data']['old_q_values'],b['data']['old_q_values']))
        update_pool(mac,memory,SCHEME,GROUPS,1,.8,'phase1')
        with patch.object(mac,'forward',side_effect=AssertionError('must compare with updated best=.8')):
            self.assertFalse(update_pool(mac,memory,SCHEME,GROUPS,2,.7,'phase2')['gate_passed'])
        self.assertEqual(memory['best_win_rate'],.8)
        self.assertEqual(memory['q_update_count'],1)

    def test_recovered_reference_uses_validation_baseline_and_accepts_tied_revisit(self):
        memory = pool()
        memory["best_win_rate"] = 0.9  # Stale stage-end test score from an archived prefix.
        initialize_validation(memory, 0.5, [97101, 97102], 32)
        mac = MAC()
        result = update_pool(mac, memory, SCHEME, GROUPS, 2, 0.5, "A-revisit", comparison="ge")
        self.assertTrue(result["gate_passed"])
        self.assertEqual(result["best_win_rate"], 0.5)
        self.assertEqual(memory["reference_q_checkpoint"], "A-revisit")
        self.assertFalse(update_pool(mac, memory, SCHEME, GROUPS, 3, 0.4, "B", comparison="ge")["gate_passed"])

    def test_reference_validation_checks_effective_seed_overlap(self):
        method = "tkpr_cpr_simple_truncated_softplus"
        config = ROOT / "configs/continual/action_preference/ts5/cpr_simple_truncated_softplus/m05_validation_shared_prefix.json"
        protocol = json.loads(config.read_text())
        effective = validate(protocol, "vdn_1ff", method)
        settings = reference_validation_settings(effective, "A")
        self.assertEqual(len(settings["seeds"]) * settings["episodes_per_seed"], 128)
        self.assertEqual(effective["reference_validation"]["comparison"], "ge")
        protocol["evaluation"].update(seeds=[10], focus_seeds=[20], task_seed_stride=10)
        protocol["reference_validation"]["seeds"] = [30]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            validate(protocol, "vdn_1ff", method)

    def test_all_q_updated_including_bootstrap_order_can_flip_trajectories_fixed(self):
        memory=pool();before=copy.deepcopy(memory);mac=MAC();hidden=mac.hidden_states
        with th.no_grad():mac.agent.weight[:,0]=th.tensor([-1.,2.,0.])
        params=copy.deepcopy(mac.agent.state_dict())
        result=update_pool(mac,memory,SCHEME,GROUPS,2,.6,'phase2',chunk_size=1)
        self.assertEqual(result['reevaluated_episodes'],2)
        self.assertEqual(result['q_vectors_updated'],14) # (3+4)*2, includes both bootstrap rows.
        self.assertEqual(result['decision_states'],10)
        self.assertEqual(result['top1_change_rate'],1.)
        self.assertEqual([t for t,_ in mac.calls],[0,1,2,0,1,2,3])
        self.assertTrue(all(not grad for _,grad in mac.calls));self.assertIs(mac.hidden_states,hidden)
        for a,b in zip(before['episodes'],memory['episodes']):
            self.assertTrue(th.equal(a['original_q_values'],b['original_q_values']))
            self.assertTrue((b['data']['old_q_values'][...,1]==2.).all())
            for field in a['data']:
                if field!='old_q_values':self.assertTrue(th.equal(a['data'][field],b['data'][field]))
            self.assertNotIn('reference_valid_mask',b)
            self.assertEqual(b['reference_q_phase'],2)
        for key,value in params.items():th.testing.assert_close(value,mac.agent.state_dict()[key])
        self.assertTrue(all(p.grad is None for p in mac.agent.parameters()))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'success.th';History.save(path,memory);restored=History.load(path)
            self.assertEqual(restored['q_update_count'],1)
            self.assertEqual(restored['reference_checkpoint'],'phase0/agent.th')
            self.assertEqual(restored['reference_q_checkpoint'],'phase2')
            th.testing.assert_close(restored['episodes'][1]['data']['old_q_values'],memory['episodes'][1]['data']['old_q_values'])

    def test_config_and_native_topk_loss_and_per_task_sampling(self):
        for seed in (2222,3535):
            new=json.loads((ROOT/f'configs/continual/action_preference/ts5/own_policy/tkpr_cpr_simple_seed{seed}.json').read_text())
            effective=validate(new,'vdn_1ff','tkpr_cpr_simple')
            self.assertEqual(effective['action_set']['batch_episodes_per_task'],8)
            self.assertNotIn('reference_confidence_threshold',effective['tkpr_cpr_simple'])
        mac=MAC();memory=pool();outputs=[]
        for method in ('topk_preference','tkpr_cpr_simple'):
            settings=dict(effective['tkpr_cpr_simple'],batch_episodes=8,batch_episodes_per_task=8)
            pref=RankingPreference(method,settings,np.random.default_rng(2222),SCHEME,GROUPS,None)
            self.assertIs(pref.loss,topk_preference);self.assertFalse(pref.use_reference_valid_mask)
            outputs.append(pref.task_loss(mac,memory,memory['episodes'])[0])
            for i,task in enumerate('ABCD'):pref.history[i]=dict(memory,task=task,phase=i)
            pref.task='E';samples=pref.sample();self.assertEqual([len(ids) for _,ids in samples],[8]*4)
        th.testing.assert_close(outputs[0],outputs[1])
        grads=[th.autograd.grad(loss,tuple(mac.agent.parameters())) for loss in outputs]
        th.testing.assert_close(grads[0],grads[1])


if __name__=='__main__':unittest.main()

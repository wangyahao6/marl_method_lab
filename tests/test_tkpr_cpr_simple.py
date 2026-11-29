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
from action_set_protocol import validate
from drivers.continual.memory import History
from drivers.continual.memory.cpr_simple import initialize_pool,update_pool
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

    def test_config_and_loss_and_sampling_equal_to_pertask8(self):
        for seed in (2222,3535):
            base=json.loads((ROOT/f'configs/continual/action_preference/ts5/own_policy/tkpr_k1_per_task8_seed{seed}.json').read_text())
            new=json.loads((ROOT/f'configs/continual/action_preference/ts5/own_policy/tkpr_cpr_simple_seed{seed}.json').read_text())
            effective=validate(new,'vdn_1ff','tkpr_cpr_simple')
            base.pop('id');new.pop('id');self.assertEqual(base.pop('tkpr_k1_per_task8'),new.pop('tkpr_cpr_simple'));self.assertEqual(base,new)
            self.assertEqual(effective['action_set']['batch_episodes_per_task'],8)
            self.assertNotIn('reference_confidence_threshold',effective['tkpr_cpr_simple'])
        mac=MAC();memory=pool();outputs=[]
        for method in ('tkpr_k1_per_task8','tkpr_cpr_simple'):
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

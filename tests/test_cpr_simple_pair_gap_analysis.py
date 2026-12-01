"""Small offline checks for weighting domains and unordered pair intersection."""
import math
import unittest
import torch as th

from analyze_cpr_simple_selected_pair_gap import summarize,compare_references


class PairGapAnalysisTest(unittest.TestCase):
    def test_pair_and_state_weighting_and_quantiles(self):
        gap=th.zeros(3,3,3);selected=th.zeros_like(gap,dtype=th.bool)
        for state,i,j,value in ((0,0,1,1.),(0,0,2,3.),(1,0,1,5.)):
            gap[state,i,j]=value;selected[state,i,j]=True
        gap[2]=1000 # No-pair states must not enter the mean as zero or as an observation.
        r=summarize(gap,selected)
        self.assertEqual(r['valid_pairs'],3);self.assertEqual(r['valid_states'],2)
        self.assertEqual(r['pair_weighted_mean'],3.)
        self.assertEqual(r['state_weighted_mean'],3.5)
        self.assertEqual(r['pair_weighted_median'],3.)
        self.assertAlmostEqual(r['pair_weighted_p10'],1.4)
        self.assertAlmostEqual(r['pair_weighted_p90'],4.6)

    def test_intersection_handles_top1_switch_and_illegal_actions(self):
        old=th.tensor([[3.,2.,1.,0.,1000.],[1.,0.,0.,0.,0.]])
        new=th.tensor([[0.,3.,2.,1.,-1000.],[100.,0.,0.,0.,0.]])
        legal=th.tensor([[True,True,True,True,False],[True,False,False,False,False]])
        decisions=th.tensor([True,True]);settings=dict(k=1,min_gap=.5,q_scale_floor=.1,temperature=1.,weight=1.)
        a,b,ac,bc,c=compare_references(old,new,legal,decisions,settings)
        self.assertEqual(a['valid_pairs'],3);self.assertEqual(b['valid_pairs'],3)
        self.assertEqual(c['common_pairs'],1);self.assertEqual(c['added_pairs'],2)
        self.assertEqual(c['disappeared_pairs'],2);self.assertEqual(c['direction_flipped_common_pairs'],1)
        self.assertAlmostEqual(ac['pair_weighted_mean'],1/math.sqrt(1.25),places=6)
        self.assertAlmostEqual(bc['pair_weighted_mean'],3/math.sqrt(1.25),places=6)
        for key in ('pair_weighted','state_weighted'):
            self.assertAlmostEqual(c[key+'_overall_delta'],c[key+'_common_delta']+c[key+'_membership_component'])


if __name__=='__main__':unittest.main()

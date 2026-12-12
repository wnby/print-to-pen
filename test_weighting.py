"""Check how a different unit of averaging can reverse a comparison."""
from fractions import Fraction as Q
from itertools import permutations,product
import unittest

from weighting import aggregate
from verify_weighting import cut,means


class Weighting(unittest.TestCase):
    def test_opposite_averages(self):
        row=[{"f":3,"hits_print":2,"hits_tier":1,"hits_blank":1},
             {"f":12,"hits_print":5,"hits_tier":7,"hits_blank":4}]
        key=("blank","print","tier")
        out=aggregate(row,key,"f")
        self.assertGreater(out["model_gain_tier"],0)
        self.assertLess(out["pool_gain_tier"],0)
        self.assertAlmostEqual(out["pool_gain_tier"],-1/15)
        inputs=[(r["f"],{k:Q(r["hits_"+k]) for k in key}) for r in row]
        for k,value in means(inputs,key).items():
            self.assertAlmostEqual(value,out[k])

    def test_equal_failure_counts(self):
        examples=[dict(f=4,hits_blank=1,hits_print=1.5,hits_first=2),
                  dict(f=4,hits_blank=3,hits_print=2.1,hits_first=.5)]
        result=aggregate(examples,["blank","print","first"],"f")
        for suffix in ("blank","print","first","gain_blank","gain_first"):
            self.assertAlmostEqual(result["model_"+suffix],result["pool_"+suffix])

    def test_mixed_quota_with_ties(self):
        outcomes=[3,0,3,1]
        for s in product((0,1,2),repeat=4):
            orders=[t for t in permutations(range(4)) if [s[i] for i in t]==sorted(s)]
            for q in range(13):
                n,r=divmod(q,3)
                exact=sum(sum(outcomes[i] for i in t[:n])+(Q(r,3)*outcomes[t[n]] if r else Q(0))
                          for t in orders)/len(orders)
                self.assertEqual(cut(s,outcomes,Q(q,3)),exact)


if __name__=="__main__":
    unittest.main()

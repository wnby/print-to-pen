"""Small exhaustive and adversarial checks for quota and cost arguments."""
from fractions import Fraction as R
from itertools import product
import unittest

import numpy as np
import pandas as pd

from analyze import eligible_pool
from ordering import analyze_pool, limits
from two_rounds import evaluate, best_mixture, Rule


class DiagnosticTests(unittest.TestCase):
    def test_validate_before_eligibility_and_sign(self):
        frame = pd.DataFrame(dict(uid=["a","b","c"], b=[1.,2.,-1.],
                                  h=[-1.,1.,1.], p=[-1.,1.,2.], g01=[1.,1.,1.]))
        self.assertEqual(len(eligible_pool(frame, ["p", "g01"])), 2)
        for field, idx, value in [("b", 2, np.nan), ("p", 1, -np.inf),
                                  ("h", 0, np.nan), ("h", 2, np.inf),
                                  ("uid", 2, "a"), ("h", 0, 1.)]:
            bad = frame.copy()
            bad.loc[idx, field] = value
            with self.subTest(field=field, index=idx), self.assertRaises(ValueError):
                analyze_pool(bad)
        frame.loc[2, "g01"] = np.nan
        with self.assertRaises(ValueError):
            eligible_pool(frame, ["p", "g01"])

    def test_every_boundary(self):
        for n in range(1,8):
            k=np.arange(n+1)
            for m in range(n+1):
                for j,h in product(range(m+1),range(n-m+1)):
                    lo,avg,hi=limits(n,j+h,m,j,k)
                    target=[np.cumsum(np.r_[0,t]) for t in product((0,1),repeat=n)
                            if sum(t[:m])==j and sum(t[m:])==h]
                    np.testing.assert_array_equal(lo,np.min(target,axis=0))
                    np.testing.assert_array_equal(hi,np.max(target,axis=0))
                    np.testing.assert_allclose(avg,np.mean(target,axis=0))
                    self.assertEqual(int((np.minimum(k,j+h)-hi).sum()),(m-j)*h)

    def test_ask_only_the_boundary(self):
        y=np.array([True,False,False,True])
        p=np.array([[0,1],[0,0],[1,1],[1,0]],bool)
        for k,j,l,cost,hits in [(4,1,2,4,2),(3,1,2,6,2),(2,1,2,4,1),
                                 (1,1,2,6,0),(1,2,1,6,0),(1,2,0,4,R(1,2))]:
            result=evaluate(p,y,k,j,l)
            self.assertEqual((result.calls,result.hits),(cost,hits))

    def test_hull_versus_every_random_pair(self):
        # Include duplicate costs, a dominated point and a horizontal optimum.
        candidates=[Rule(i+1,0,q,R(h)) for i,(q,h) in enumerate(
            [(5,1),(5,2),(6,2),(7,4),(8,4),(9,5),(10,5)])]
        for steps in range(22):
            limit=R(5)+R(steps,4)
            a,b,w,cost,hits,price=best_mixture(candidates,limit)
            values=[r.hits for r in candidates if r.calls<=limit]
            for x,y in product(candidates,repeat=2):
                if x.calls<limit<y.calls:
                    t=(limit-x.calls)/(y.calls-x.calls)
                    values.append(x.hits*(1-t)+y.hits*t)
            self.assertEqual(hits,max(values))
            self.assertLessEqual(cost,limit)
            self.assertEqual(price*(limit-cost),0)
            self.assertEqual(a.hits*(1-w)+b.hits*w,hits)


if __name__=="__main__":
    unittest.main()

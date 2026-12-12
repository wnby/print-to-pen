"""Small exchange-rate cases including ties and a deliberately bad screen."""
import itertools
from fractions import Fraction
import unittest

import numpy as np

from review_cost import costs, weighted
from verify_review import partial, top


class CostTests(unittest.TestCase):
    def test_tied_failure_and_exact_boundary(self):
        b=[1,2,3,4,5]
        p=[2,1,1,2,2]
        y=[0,1,0,0,1]
        cells,price = costs(b,p,y,list("abcde"),{})
        self.assertEqual(cells[-1]["hits"],.5)
        self.assertEqual(cells[-1]["extra"],1)
        self.assertEqual(cells[-1]["threshold"],5)
        diff={r["price"]:r["difference"] for r in price if r["coverage"]==100}
        self.assertLess(diff[5],0)
        self.assertGreater(diff[10],0)

    def test_no_finite_price(self):
        cells,price=costs([1,2,3,4,5],[5,4,3,2,1],[1,0,0,0,0],list("abcde"),{})
        self.assertTrue(all(r["threshold"] is None for r in cells))
        self.assertTrue(all(r["difference"]<=0 for r in price))

    def test_gate_uses_id(self):
        b=[1,2,2,4,5]
        p=[4,1,0,2,2]
        cells,_=costs(b,p,[0,0,1,0,1],list("acbde"),{})
        self.assertEqual((cells[1]["gate_tie"],cells[1]["hits"]),(1,1))
        self.assertEqual(top([dict(b=i,y=y) for i,y in zip(b,[0,0,1,0,1])],2,"b"),Fraction(1,2))

    def test_all_five_case_outcomes(self):
        b = np.array([1.,1.,1.,3.,5.])
        p = np.array([2.,2.,1.,1.,5.])
        combos = [t for t in itertools.product(range(3),repeat=5) if sum(t)]
        for labels in itertools.product(range(2),repeat=5):
            y = np.array(labels)
            if not y.any():
                continue
            w = np.array([v for v in combos if y@v>0],dtype=np.int32)
            ordered = [(i,p[i],int(y[i])) for i in range(len(p))]
            check = [partial(ordered,list(map(int,v))) for v in w]
            np.testing.assert_allclose(weighted(b,p,y,w),check,rtol=0,atol=1e-14)


if __name__=="__main__":
    unittest.main()

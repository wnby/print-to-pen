"""Budget reallocation, ties across the print boundary and score access."""
from fractions import Fraction
from math import ceil
from unittest import TestCase, main

import numpy as np

from common_budget import allocate, cut, resampled
from review_cost import COVER
from verify_budget import materialize, rerank


class CommonTests(TestCase):
    def test_every_size(self):
        rng = np.random.default_rng(100)
        for n in range(1,66):
            uid = list(rng.permutation(n))
            b = rng.integers(1,5,n).tolist()
            p = rng.integers(-2,3,n).tolist()
            x = sorted((dict(uid=uid[i],b=b[i],p=p[i]) for i in range(n)),
                       key=lambda r:(r["b"],r["uid"]))
            for coverage in COVER:
                count = ceil(n*coverage/100)
                permitted = {row["uid"] for row in x[:count]}
                seen = []
                def ask(indices):
                    seen.append(indices)
                    self.assertEqual({uid[i] for i in indices},permitted)
                    return [p[i] for i in indices]
                requested,groups = allocate(b,uid,coverage,ask)
                self.assertEqual(len(seen),int(count>0))
                self.assertEqual(len(requested),count)
                for price in (1,2,5,10,20,50,10**6):
                    quota = min(n,ceil(n/5)+(n-count)//price)
                    reviews = cut(groups,quota)
                    self.assertEqual(sum(reviews.values()),quota)
                    direct = rerank(x,count,quota)
                    self.assertEqual([reviews.get(i,0) for i in range(n)],[direct[i] for i in uid])

    def test_unseen_values(self):
        # The five-case prefix has a tied blank cutoff and tied print scores.
        called,groups = allocate([1,1,2,2,2],list("aebcd"),60,lambda ids:[2,1,1])
        self.assertEqual(called,[0,1,2])
        self.assertEqual(cut(groups,1),{1:Fraction(1,2),2:Fraction(1,2)})
        self.assertEqual(cut(groups,4)[3],Fraction(1,2))
        with self.assertRaises(ValueError):
            allocate([1,2],["x","y"],100,lambda ids:[1,float("inf")])

    def test_weighted_reallocation(self):
        rng = np.random.default_rng(737)
        for n in (1,2,3,8,22,50):
            b,p = rng.integers(1,6,size=(2,n))
            y = rng.integers(0,2,n)
            y[0]=1
            w = rng.integers(0,4,(64,n),dtype=np.int32)
            w[:,0]+=1
            original = [(j,int(b[j]),int(p[j]),int(y[j])) for j in np.argsort(b,kind="stable")]
            expected = [materialize(original,list(map(int,row))) for row in w]
            np.testing.assert_allclose(resampled(b,p,y,w),expected,rtol=0,atol=1.e-13)

    def test_reject_invalid_pool(self):
        with self.assertRaises(ValueError):
            allocate([1,2],[0,0],0,None)
        with self.assertRaises(ValueError):
            allocate([-1,2],[0,1],40,None)
        with self.assertRaises(ValueError):
            allocate([1,2],[0,1],100,lambda ids:[1])


if __name__=="__main__":
    main()

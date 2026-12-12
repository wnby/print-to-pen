"""Independent small-panel enumerations with constructed scores only."""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations
import unittest

try:
    import numpy as np
    import reuse
except ModuleNotFoundError as missing:
    if missing.name not in {"numpy","PIL"}:
        raise
    reuse=None


@lru_cache(None)
def orders(scores):
    """Every possible linear ordering consistent with ties."""
    return [p for p in permutations(range(len(scores)))
            if all(scores[i]<=scores[j] for i,j in zip(p,p[1:]))]


def exact(pool,panel,policy):
    """Average over all recipients of extra reviews and all compatible orders."""
    h=pool["hand"]
    n=len(h)
    k=(n+4)//5
    w=len(panel)
    slots=n+w*k
    found=0
    score=pool["b"]
    if policy=="first":
        j=panel[0]
        found=sum(int(a<0) for a in h[:,j])
        panel=panel[1:]
        slots-=n
        if not panel:
            return Fraction(found)
        score=h[:,j]
    if policy=="print":
        score=pool["p"]
        slots-=n
    whole,more=divmod(min(slots,n*len(panel)),len(panel))
    count=hits=0
    for extra in combinations(panel,more):
        for rank in orders(tuple(score)):
            count+=1
            hits+=sum(int(h[i,j]<0) for j in panel for i in rank[:whole+int(j in extra)])
    return found+Fraction(hits,count)


@unittest.skipIf(reuse is None,"The budget replay needs NumPy and Pillow")
class TestReuse(unittest.TestCase):
    def fixture(self):
        return dict(key="m",ids=["a","b","c","d"],b=np.array([2,2,3,2]),p=np.array([1,3,1,1]),
                    hand=np.array([[2,1,0,-1],[-2,1,1,-1],[2,2,-1,-3],[-1,1,-1,-3]]),
                    scenes=[dict(uid="s"+str(k)) for k in range(4)])

    def test_exhaustive_ordered_panels(self):
        a=self.fixture()
        results,first,actions=reuse.specific(a,(1,2,3,4))
        self.assertEqual(len(results),12)
        self.assertEqual(len(actions),24)
        for row in results:
            w=row["w"]
            method=row["rule"]
            panels=list(permutations(range(4),w))
            hits=sum(exact(a,g,method) for g in panels)
            den=sum(int((a["hand"][:,g]<0).sum()) for g in panels)
            self.assertAlmostEqual(row["recall"],float(hits/den),13)
            self.assertAlmostEqual(row["expected_hits"],float(hits/len(panels)),13)
            self.assertAlmostEqual(row["expected_failures"],den/len(panels),13)
            self.assertEqual(row["spent"]+row["unused"],row["allowance"])
            self.assertEqual(row["prints"]+row["reference"]+row["reviews_after_ranking"],row["spent"])
        for j,ref in enumerate(first):
            group=(j,)+tuple(i for i in range(4) if i!=j)
            self.assertAlmostEqual(ref["hits"],float(exact(a,group,"first")),13)

    def test_every_quota(self):
        scores=(3,1,3,3)
        ranks=orders(scores)
        for count in range(1,6):
            for slots in range(4*count+1):
                q,r=divmod(slots,count)
                survivors=np.zeros(4)
                cases=0
                for choice in combinations(range(count),r):
                    for group in ranks:
                        for i in range(count):
                            cases+=1
                            for j in group[:q+int(i in choice)]:
                                survivors[j]+=1
                np.testing.assert_allclose(reuse.split(scores,slots,count),survivors/cases,rtol=0,atol=1e-13)
        self.assertEqual(reuse.split(scores,0,0).sum(),0)
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            reuse.split(scores,9,2)

    def test_repeated_groups(self):
        pool=self.fixture()
        ids=np.array([0,1,1,2])
        weights=np.array([[0,0,0],[0,1,0],[1,0,0],[1,0,1],[1,1,1],[1,2,2],[4,6,0],[8,2,4]])
        got=reuse.on_draws(pool,ids,weights)
        self.assertTrue(np.isnan(got[0]).all())
        for row,counts in zip(got[1:],weights[1:]):
            ix=np.repeat(np.arange(4),counts[ids])
            larger=dict(pool)
            for name in ("hand","b","p"):
                larger[name]=pool[name][ix]
            larger["scenes"]=[pool["scenes"][i] for i in ix]
            result,_,_=reuse.specific(larger,(4,))
            np.testing.assert_allclose(row,[a["recall"] for a in result],rtol=0,atol=1e-14)

    def test_no_discoveries_or_one_image(self):
        pool=self.fixture()
        pool.update(hand=np.zeros((4,4)))
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            reuse.specific(pool,(1,2,4))
        pool.update(hand=-np.ones((1,4)),scenes=[dict(uid="s1")],p=np.ones(1),b=np.ones(1))
        rows,_,_=reuse.specific(pool,(1,2,4))
        self.assertTrue(all(r["recall"]==1. for r in rows))


if __name__=="__main__":
    unittest.main()

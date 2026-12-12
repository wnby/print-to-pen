"""Tests use only constructed numbers and do not touch any image scores."""
import itertools
import unittest

try:
    import numpy as np
    import writers as w
except ModuleNotFoundError as missing:
    if missing.name not in {"numpy","PIL"}:
        raise
    w=None


@unittest.skipIf(w is None,"The crossed panel replay needs NumPy and Pillow")
class TestWriters(unittest.TestCase):
    def test_empirical_upper_bound(self):
        f=np.array([3,3,2,2,0,0])
        u=w.weights(-f,3)
        self.assertEqual(u.tolist(),[1,1,.5,.5,0,0])
        self.assertEqual(u@f, max(sum(f[k] for k in c) for c in itertools.combinations(range(6),3)))

    def test_resampled_tie_cut(self):
        # Compare the grouped fast path with literal repeated records and a tie.
        f=np.array([0,3,2,1,1,2])
        first=np.array([1,1,0,1,1,1])
        b=np.array([0,1,1,1,2,3])
        pool=np.array(list(itertools.product(range(3),repeat=6)))
        k=(pool.sum(1)+4)//5
        got=w.grouped_hits((b,first),f,pool,k)
        gold=[]
        for row,take in zip(pool,k):
            cells=list(zip(np.repeat(first,row),np.repeat(b,row),np.repeat(f,row)))
            answer=0
            for _,group in itertools.groupby(sorted(cells),lambda r:r[:2]):
                items=list(group)
                n=min(take,len(items))
                answer+=n*sum(x[-1] for x in items)/len(items)
                take-=n
            gold.append(answer)
        np.testing.assert_allclose(got,gold,rtol=0,atol=1e-12)

    def test_transfer_holds_out_the_reference(self):
        from writer_policy import assign
        cases=[dict(uid=str(j),object="cup",word="steel") for j in range(3)]
        ranks=assign([dict(b=b,p=p) for b,p in zip([.3,.1,.2],[-.4,0,.2])])
        hand=np.array([[-1.,-.4,+1.],[+1.,+.1,-.6],[.1,.2,.3]])
        stats,people,_,pool=w.outcome("unit",cases,["0","1","2"],ranks,hand)
        self.assertAlmostEqual(stats["print"],2/3)
        self.assertAlmostEqual(stats["blank"],1/3)
        self.assertAlmostEqual(stats["prior"],2/6)
        self.assertAlmostEqual(stats["fixed_best"],2/3)
        self.assertAlmostEqual(stats["adaptive_best"],1)
        self.assertAlmostEqual(stats["disagree"],4/9)
        self.assertEqual(stats["pairs"],3)
        self.assertEqual(stats["concord_print"],1)
        self.assertEqual(stats["concord_blank"],1/3)
        self.assertEqual([r["prior_hits"] for r in people],[1,1,0])
        out=w.replay(pool,"writer",["0","1","2"],np.array([[3,0,0],[0,0,3],[1,1,1]]))
        np.testing.assert_allclose(out,[[1,0],[-1,0],[1/3,0]])

    def test_empty_draw_and_repeated_photographs(self):
        pool=dict(cases=[dict(word="x"),dict(word="x"),dict(word="y")],
                  f=np.array([2,0,0]),b=np.array([.1,.1,.4]),p=np.array([-.2,-.1,.5]))
        a=w.replay(pool,"word",["x","y"],np.array([[0,2],[2,0],[1,1]]))
        self.assertTrue(np.isnan(a[0]).all())
        np.testing.assert_allclose(a[1:],[[.25,.25],[.5,.5]])


if __name__=="__main__":
    unittest.main()

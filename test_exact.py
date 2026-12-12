"""Check exact selection and its cost statements on independent test inputs."""
import itertools
import unittest
import numpy as np

from certificate import certificate
from exact import DYADIC, filter_exact, strict_rank
from opacity import bins, from_scores, select


class ExactTests(unittest.TestCase):
    def trial(self,b,k,**settings):
        n=len(b)
        seen=set()
        def ask(ix,j):
            for i in ix:
                self.assertTrue(1<=j<=32 and (i,j) not in seen)
                seen.add((i,j))
            return b[ix,j-1]

        w,d=filter_exact(n,k,ask,**settings)
        self.assertEqual(len(seen),d["calls"])
        z=bins(b)
        np.testing.assert_array_equal(w,from_scores(z,k))
        _,q,_=select(n,k,lambda ix,j:b[ix,j-1])
        v=int((b[:,:-1]&~b[:,1:]).any(1).sum())
        failed=d["first"]<32 and int((z<=d["first"]).sum())<=k
        self.assertEqual(int(failed),d["fallback"])
        self.assertLessEqual(d["calls"],q+d["pilot_calls"]+(n if failed else v))
        if not d["at_full"] and not failed:
            bad=int(((z>d["first"])&b[:,d["first"]-1]).sum())
            self.assertLessEqual(d["calls"],q+d["pilot_calls"]+bad)
        return d

    def test_arbitrary_nonmonotone_tables(self):
        rng=np.random.default_rng(123456)
        for n in (2,9,63,128):
            for p in (0.,.2,.5,.9,1.):
                b=rng.random((n,32))<p
                for k in sorted({1,n,(n+4)//5}):
                    q,_=certificate(b,k)
                    for j in DYADIC:
                        d=self.trial(b,k,first=j)
                        self.assertLessEqual(q,d["calls"])
                    for a in sorted({1,n,min(n,32)}):
                        d=self.trial(b,k,ids=rng.choice(n,a,replace=False))
                        self.assertLessEqual(q,d["calls"])

    def test_finite_population_tail(self):
        for n in range(1,10):
            for k in range(1,n+1):
                for a in range(1,n+1):
                    r,p=strict_rank(n,k,a)
                    counts=[sum(i<k for i in ids) for ids in itertools.combinations(range(n),a)]
                    self.assertAlmostEqual(p,sum(x>=r for x in counts)/len(counts))
                    self.assertLessEqual(p,.1)
                    self.assertGreater(sum(x>=r-1 for x in counts)/len(counts),.1)

    def test_mixed_tied_and_inconsistent(self):
        b=np.arange(1,33)>=np.array([1,1,2,2,4,5,7,9,12,16,17,33])[:,None]
        b[8,1]=True
        b[10,0]=True
        for k in (1,2,4,5,9,11):
            for j in DYADIC:
                self.trial(b,k,first=j)
            for a in (1,3,6,11):
                r,p=strict_rank(len(b),k,a)
                ids=list(itertools.combinations(range(len(b)),a))
                fall=sum(self.trial(b,k,ids=np.array(u))["fallback"] for u in ids)
                self.assertLessEqual(fall/len(ids),p+1e-12)

    def test_earlier_flip_does_not_change_review(self):
        b=np.zeros((2,32),dtype=bool)
        b[0,0]=1
        b[1,1:]=1
        for j in DYADIC:
            w,_=filter_exact(2,1,lambda i,h:b[i,h-1],first=j)
            np.testing.assert_array_equal(w,[0.,1.])

    def test_no_savings_guarantee(self):
        b=np.zeros((6,32),dtype=bool)
        d=self.trial(b,2,first=1)
        self.assertEqual(d["fallback"],1)
        self.assertEqual(d["calls"],12)
        self.assertEqual(certificate(b,2)[0],6)
        b[:,:]=1
        d=self.trial(b,2,first=1)
        self.assertEqual(d["calls"],36)
        self.assertEqual(certificate(b,2)[0],36)

    def test_verified_prefix_can_pay_one_per_reversal(self):
        # A wins only at 1. B and C always choose the word. Verification
        # rejects A, leaving a valid prefix bigger than the single slot.
        b=np.ones((3,32),dtype=bool)
        b[0,1:]=False
        d=self.trial(b,1,first=1)
        weights,reference,_=select(3,1,lambda ix,j:b[ix,j-1])
        np.testing.assert_array_equal(weights,[0.,.5,.5])
        self.assertEqual(reference,13)
        self.assertEqual(d["fallback"],0)
        self.assertEqual(d["calls"],14)
        self.assertEqual(d["pilot_calls"],0)

    def test_bad_settings(self):
        for kw in ({"first":3},{"ids":[1,1]},{"ids":[-1]},{"ids":[]},{"first":2,"ids":[1]}):
            with self.assertRaises(ValueError):
                filter_exact(3,1,None,**kw)

    def test_certificate_by_enumerating_every_completion(self):
        # Two queries per row. First ask level 2, then level 1 on positives.
        for n in (2,3):
            tables=np.array(list(itertools.product((False,True),repeat=2*n))).reshape(-1,n,2)
            bins2=np.where(~tables[:,:,1],3,np.where(tables[:,:,0],1,2))
            for k in range(1,n+1):
                weights=np.array([from_scores(z,k) for z in bins2])
                for i,b in enumerate(tables):
                    differs=(weights!=weights[i]).any(1)
                    flips=(tables[differs]!=b).reshape(int(differs.sum()),n*2)
                    opt=next(int(mask.sum()) for mask in sorted(tables.reshape(-1,n*2),key=np.sum)
                             if (flips&mask).any(1).all())
                    self.assertEqual(certificate(b,k)[0],opt)


if __name__=="__main__":
    unittest.main()

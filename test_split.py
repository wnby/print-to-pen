"""Finite checks for order sampling, reversals and policy-only access."""
import itertools
import unittest

import numpy as np

from opacity import bins, from_scores, select
from split_search import pilot_rank, reference_bins, select_split


class SplitTests(unittest.TestCase):
    def test_probability_without_replacement(self):
        for n in range(1, 9):
            for k in range(1, n + 1):
                for a in range(1, n + 1):
                    r, tail = pilot_rank(n, k, a)
                    x = [sum(i < k-1 for i in subset)
                         for subset in itertools.combinations(range(n), a)]
                    self.assertAlmostEqual(tail, sum(v >= r for v in x) / len(x))
                    self.assertLessEqual(tail, 0.1)
                    self.assertGreater(sum(v >= r-1 for v in x) / len(x), 0.1)

    def test_monotone_thresholds(self):
        first_flip = np.r_[np.arange(1,34), 1, 1, 12, 32, 33, 33, 33]
        d = first_flip[:,None] <= np.arange(1,33)
        for t in range(1, 33):
            np.testing.assert_array_equal(reference_bins(d, t), first_flip)
            for k in (1, 2, 8, 20, 35, 38):
                p, _ = select_split(len(d), k, lambda i,j:d[i,j-1], first=t)
                np.testing.assert_array_equal(p, from_scores(first_flip,k))

    def test_arbitrary_grid_and_bound(self):
        rng = np.random.default_rng(975)
        for fraction in (0, 1, 8, 20):
            flip = rng.integers(1, 34, size=53)
            d = np.arange(1,33) >= flip[:,None]
            d[:fraction] = rng.random((fraction,32)) < 0.5
            original = bins(d)
            for k in (1, 10, 50):
                select0, cost, _ = select(len(d),k,lambda i,j:d[i,j-1])
                for j in range(1,33):
                    p, info = select_split(len(d),k,lambda i,h:d[i,h-1],first=j)
                    alternate = reference_bins(d, j)
                    np.testing.assert_array_equal(p, from_scores(alternate,k))
                    self.assertLessEqual(np.sum(abs(p-select0))/2, fraction+1e-9)
                    if j == 32:
                        np.testing.assert_array_equal(p, select0)
                        self.assertEqual(cost, info["calls"])

    def test_tight_reversal_bound(self):
        d = np.zeros((2,32), dtype=bool)
        d[0,0] = True
        d[1,1:] = True
        p0, _ = select_split(2,1,lambda i,j:d[i,j-1],first=32)
        p1, _ = select_split(2,1,lambda i,j:d[i,j-1],first=1)
        np.testing.assert_array_equal(p0,[0,1])
        np.testing.assert_array_equal(p1,[1,0])

    def test_pilot_reversal_equality(self):
        # The sampled first index is itself attainable under the pilot rule.
        d=np.zeros((2,32),dtype=bool)
        d[0,:2]=True
        d[1,1:]=True
        query=lambda ix,j:d[ix,j-1]
        p0,_=select_split(2,1,query,first=32)
        p1,r=select_split(2,1,query,ids=[1],rank=pilot_rank(2,1,1)[0])
        np.testing.assert_array_equal(p0,[0.,1.])
        np.testing.assert_array_equal(p1,[1.,0.])
        self.assertEqual(r["first"],2)

    def test_prefix_probability_does_not_control_raw_flags(self):
        # Encode nominal odd bins on the full-first path only. Unasked
        # answers stay zero, including the four unflagged rows at the end.
        d=np.zeros((20,32),dtype=bool)
        for i,z in enumerate(range(1,32,2)):
            d[i,31]=True
            lo,hi=0,32
            while lo+1<hi:
                j=(lo+hi)//2
                d[i,j-1]=(z<=j)
                if z<=j:
                    hi=j
                else:
                    lo=j
        z=bins(d)
        np.testing.assert_array_equal(z,list(range(1,32,2))+[33]*4)
        self.assertEqual(pilot_rank(20,2,1),(1,.05))
        prefix=flags=0
        for i in range(20):
            _,r=select_split(20,2,lambda ix,j:d[ix,j-1],ids=[i],rank=1)
            j=r["first"]
            prefix+=int(j<32 and (z<=j).sum()<2)
            flags+=int(j<32 and d[:,j-1].sum()<2)
        self.assertEqual((prefix,flags),(1,16))

    def test_sample_order_and_cache(self):
        rng = np.random.default_rng(17)
        cases = (np.zeros((61,32),bool), np.ones((61,32),bool),
                 rng.random((61,32)) < 0.5)
        for d in cases:
            for k in (1,13,59):
                ids = rng.choice(len(d),12,replace=False)
                rank, _ = pilot_rank(len(d), k, len(ids))
                records = set()

                def query(ix,j):
                    for i in ix:
                        self.assertNotIn((i,j),records)
                        records.add((i,j))
                    return d[ix,j-1]

                p, info = select_split(len(d), k, query, ids=ids, rank=rank)
                expected = min(32,sorted([*bins(d)[ids],33])[rank-1])
                self.assertEqual(expected, info["first"])
                self.assertEqual(len(records), info["calls"])
                np.testing.assert_array_equal(p,from_scores(reference_bins(d,expected),k))

    def test_reject_repeated_indices_and_invalid_splits(self):
        for kw in ({"first":0}, {"first":33}, {"ids":[0,0],"rank":1},
                   {"ids":[0,6],"rank":2}, {"ids":[0,1],"rank":0}):
            with self.assertRaises(ValueError):
                select_split(6, 2, None, **kw)


if __name__ == "__main__":
    unittest.main()

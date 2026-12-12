"""Check the independent clock reader using synthetic tables. No GPU needed."""
import unittest
import numpy as np

from exact import filter_exact
from filter_clock import Reader, batches
from opacity import select


class TraceTests(unittest.TestCase):
    @staticmethod
    def transcript(prob, seed, method="filter"):
        n = 143
        k = (n+4)//5
        ids = [str(i) for i in range(n)]
        bits = np.random.default_rng(seed+1001).uniform(size=(n,33)) < prob
        rows, sizes = [], []

        def ask(index, t):
            rows.extend(dict(step=len(sizes),uid=ids[i],level=t,margin=-1 if bits[i,t] else 1)
                        for i in index)
            sizes.append(len(index))
            return bits[index,t]
        if method == "filter":
            members = np.random.default_rng(seed).choice(n,32,replace=False)
            w, log = filter_exact(n,k,ask,ids=members)
            log.update(method=method,n=n,k=k,seed=seed,pilot=" ".join(map(str,members)),
                       rank_misses="1",batches=batches(sizes,32))
        else:
            w, q, trace = select(n,k,ask)
            log = dict(method=method,n=n,k=k,rank_misses="0",seed="",pilot="",calls=q,
                       rounds=len(trace),pilot_calls=0,first=32,sampled=0,rank=0,fallback=0,
                       batches=batches(sizes,32))
        return rows, ids, log, w

    def test_exact_recovery(self):
        modes = set()
        for seed in range(101):
            prob = seed/100.
            reference = None
            for method in ("search","filter"):
                rows, ids, run, w = self.transcript(prob, seed, method)
                predicted = Reader(rows,ids).read(run,seed)
                np.testing.assert_array_equal(predicted,w)
                if method == "search":
                    reference = w
                else:
                    modes.add((run["first"]==32,bool(run["fallback"])))
                    np.testing.assert_array_equal(predicted,reference)
        self.assertEqual(modes,{(True,False),(False,True),(False,False)})

    def test_corrupt_log(self):
        for field, value in (("level",0),("uid","none"),("step",3),("margin","nan")):
            rows, ids, run, _ = self.transcript(.6,8)
            rows[0][field] = value
            with self.assertRaises(AssertionError):
                Reader(rows,ids).read(run,8)

    def test_control_fields(self):
        for field in ("rank","calls","n","fallback","batches","pilot_calls","rounds","k","seed"):
            rows, ids, run, _ = self.transcript(.6,8)
            run[field] += 1
            with self.assertRaises(AssertionError):
                Reader(rows,ids).read(run,8)

    def test_packing(self):
        for cap, expected in [(1,98),(8,14),(16,8),(32,5),(64,4),(0,4)]:
            self.assertEqual(batches([1,32,33,32],cap),expected)


if __name__=="__main__":
    unittest.main()

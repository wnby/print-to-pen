"""Pilot-only selection, boundary groups, sentinel behavior and billed rounds."""
import unittest

import numpy as np

from pilot_pair import limited, RULES
from verify_pilot_pair import independently


class PairedPilotTests(unittest.TestCase):
    def controlled(self,grid,k,mode):
        history=[]

        def ask(indices,level):
            self.assertIn(level,range(1,33))
            self.assertTrue(len(indices))
            keys={(int(i),level) for i in indices}
            self.assertEqual(len(keys),len(indices))
            self.assertTrue(all(not (keys & old) for old in history))
            history.append(keys)
            return grid[indices,level-1]

        w,report=limited(len(grid),k,ask,np.arange(32),mode)
        self.assertEqual(len(history),report["rounds"])
        self.assertEqual(len(set().union(*history)),report["calls"])
        self.assertAlmostEqual(w.sum(),k)
        return w,report

    def test_constant_paths_and_sentinels(self):
        for label in (True,False):
            for k in (1,7,40):
                for policy in RULES[:-1]:
                    w,info=self.controlled(np.full((40,32),label),k,policy)
                    np.testing.assert_allclose(w,np.full(40,k/40))
                    if policy.startswith("adj"):
                        self.assertEqual(info["first"],1 if label else 33)
                        if not label and k<40:
                            self.assertEqual(info["calls"],40)
                            self.assertEqual(info["second"],32)

    def test_under_and_exact_fit(self):
        replies=np.zeros((50,32),dtype=bool)
        replies[:7,11:]=True
        replies[32:,12:]=True
        # Rank 7 of the pilot is 12. Seven word wins leave three slots outside.
        adj,x=self.controlled(replies,10,"adj7")
        toward,y=self.controlled(replies,10,"toward7")
        self.assertEqual((x["second"],y["second"]),(11,13))
        self.assertAlmostEqual(adj[32],3/43)
        self.assertAlmostEqual(toward[32],3/18)
        replies[32:35,11]=True
        exact,z=self.controlled(replies,10,"adj7")
        self.assertEqual(z["second"],0)
        self.assertEqual(np.count_nonzero(exact),10)

    def test_nonmonotone_tables(self):
        rng=np.random.default_rng(443)
        for n in (34,56,101):
            k=(n+4)//5
            for p in (.07,.2,.5,.9):
                bits=rng.random((n,32))<p
                y=np.arange(n)%3==0
                independent=independently(bits.tolist(),y.tolist(),k)
                for mode in RULES[:-1]:
                    w,rr=self.controlled(bits,k,mode)
                    control=independent(set(range(32)),mode)
                    for field in ("first","second","pilot_calls","rank","calls","rounds"):
                        self.assertEqual(rr[field],control[field])
                    self.assertAlmostEqual((w@y)/y.sum(),float(control["recall"]))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            limited(41,9,lambda ids,j:np.full(len(ids),np.nan),range(32),"stop2")
        with self.assertRaises(ValueError):
            limited(41,9,None,[0]*32,"adj7")

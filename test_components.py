"""Small exact examples for ranking, weighting and source-to-target review."""
import unittest

import numpy as np

from components import tiers, total_rank, cells


class ComponentsTest(unittest.TestCase):
    def test_print_tier_precedes_unbounded_blank_and_preserves_ties(self):
        b = np.array([2.1, 2.1, -4000, 9300, -4000, 0.01])
        p = np.array([-0.2, -0.1, 0, -0.0001, 0.1, -2])
        order = tiers(b,p)
        self.assertEqual(list(np.argsort(order, kind="stable")), [5,0,1,3,2,4])
        self.assertEqual(order[0],order[1])
        self.assertEqual(order[2],order[4])

    def test_aggregate_uses_twice_midranks_then_the_hash(self):
        # Ties within each list and equal totals across lists.
        score = [np.array([0,0,1,1]), np.array([1,1,0,0])]
        a,b = total_rank(score, ["z","a","b","c"])
        self.assertEqual(list(a), [10]*4)
        self.assertEqual(list(b), [4,1,2,3])
        with self.assertRaises(AssertionError):
            total_rank(score, ["a","a","b","c"])

    def test_frac_quota_respects_target_and_source_flags(self):
        from components import ENCODERS, DECODERS, HISTORY
        # Case 0 fails only on the target. Case 4 fails the target blank.
        target = np.array([[1,-1,-1],[2,-1,1],[3,-1,1],[4,0,1],[0,-1,-1]])
        other = np.array([[-1,-1,1],[-1,-2,1],[3,-1,1],[4,0,1],[2,-5,1]])
        values = {k:other for k in ENCODERS + DECODERS}
        values["b32"] = target
        rules = {k:np.column_stack((v[:,0],tiers(v[:,0],v[:,1]),v[:,1])) for k,v in values.items()}
        rules[HISTORY] = rules["b16"]
        w = np.array([[1,1,1,1,1],[2,1,2,1,3],[0,1,1,1,2]])
        cross = cells(values,rules,np.arange(5),w,True)["b32","b16"]
        self.assertEqual(list(cross[0,:6]), [4,1,1,0.5,0.5,0])
        np.testing.assert_allclose(cross[1,:6], [6,2,2,4/3,4/3,0.5])
        self.assertTrue(np.isnan(cross[2,-3:]).all())
        self.assertTrue(np.allclose(cross[:2,-3]+cross[:2,-2],cross[:2,-1]))

    def test_preserving_a_flag_and_reranking_can_help_or_hurt(self):
        # One of three positives fits. Blank tie-breaking and print favor
        # different cases, although the mass assigned to flags never changes.
        b = np.array([0.1,0.2,0.3,0.4,0.5])
        p = np.array([0.2,-0.1,-0.8,-0.2,0.3])
        a = tiers(b,p)
        self.assertEqual((int(b.argmin()), int(a.argmin()), int(p.argmin())), (0,1,2))
        for y in ([0,1,0,0,0],[0,0,1,0,0]):
            self.assertEqual(y[p.argmin()]-y[b.argmin()],
                             (y[a.argmin()]-y[b.argmin()])+(y[p.argmin()]-y[a.argmin()]))


if __name__ == "__main__":
    unittest.main()

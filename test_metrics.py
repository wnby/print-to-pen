"""Property checks for ties, budgets, grouped ranks and source/target isolation."""
import itertools
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from bootstrap import weighted_performance
from metrics import all_scores, budget, conditional, evaluate, ranking_curve, tree
from opacity import bins, crossing, from_scores, select


class TestMetrics(unittest.TestCase):
    def test_quota_traversal_all_depths(self):
        rng = np.random.default_rng(12)
        n = 83
        rows = [rng.random((n, 32)) < .4, np.ones((n, 32), dtype=bool),
                np.zeros((n, 32), dtype=bool), rng.uniform(size=(n, 1)) < np.arange(1, 33)/33]
        for bits in rows:
            for depth in range(6):
                ranks = bins(bits, depth)
                for k in range(1, n + 1):
                    asked = set()
                    def query(indices, j):
                        for i in indices:
                            self.assertNotIn((i, j), asked)
                            asked.add((i, j))
                        return bits[indices, j - 1]
                    include, calls, _ = select(n, k, query, depth)
                    np.testing.assert_allclose(include, from_scores(ranks, k))
                    self.assertEqual(calls, len(asked))
                    self.assertLessEqual(calls, n + depth * bits[:, -1].sum())

    def test_monotone_grid_and_tree_equivalence(self):
        x = np.arange(33)[:, None] < np.arange(1, 33)[None, :]
        np.testing.assert_equal(bins(x), crossing(x))
        rng = np.random.default_rng(13)
        x = rng.random((100, 32)) < .5
        grade = tree(x[:, [7, 15, 23, 31]].astype(int))
        np.testing.assert_equal(bins(x, 2), np.where(grade > 0, (5-grade)*8, 33))

    def test_pilot_cost_and_single_opacity(self):
        from pilot import probe
        rng = np.random.default_rng(4129)
        grid = rng.random((127, 32)) < np.arange(1,33)[None,:]/32
        ids = rng.choice(127, 16, replace=False)
        history = []
        def query(a, j):
            history.extend((i, j) for i in a)
            return grid[a, j-1]
        j, observed, cost = probe(127, ids, query)
        self.assertEqual(len(history), 127+5*16)
        self.assertEqual(cost, len(set(history)))
        self.assertTrue(all((i, j) in history for i in range(127)))
        np.testing.assert_array_equal(observed, grid[:,j-1])
        for bit in [True, False]:
            j, out, cost = probe(40, np.arange(40), lambda i,j: np.full(len(i),bit))
            self.assertEqual(j, 32)
            self.assertEqual(cost, 240)
            self.assertTrue((out == bit).all())
        with self.assertRaises(ValueError):
            probe(127, [4,4], query)

    def test_bound_including_reversals(self):
        from pilot import check_levels
        rng = np.random.default_rng(214)
        y = np.arange(53) % 2 == 0
        paths = rng.random((53, 32)) < .33
        for x in (paths, np.maximum.accumulate(paths, axis=1)):
            for p in (5, 20, 55, 100):
                checks = list(check_levels(y, x, p))
                self.assertEqual(len(checks), 32)
                self.assertTrue(all(abs(r["signed_gap"]) <= r["bound"]+1e-9 for r in checks))
        self.assertTrue(all(r["exceptions"] == 0 for r in checks))

    def test_decision_tree(self):
        bits = np.array(list(itertools.product([0, 1], repeat=4)))
        out = tree(bits)
        ok = (np.diff(bits, axis=1) >= 0).all(1)
        np.testing.assert_equal(out[ok], bits[ok].sum(1))
        self.assertEqual(int(ok.sum()), 5)
        for b, v in zip(bits, out):
            if not b[3]:
                self.assertEqual(v, 0)
            elif b[1]:
                self.assertEqual(v, 3 + b[0])
            else:
                self.assertEqual(v, 1 + b[2])

    def test_quantiles(self):
        self.assertEqual([budget(n, 20) for n in (1, 5, 6, 100, 973, 1134)], [1, 1, 2, 20, 195, 227])

    def test_tied_blocks(self):
        y = np.array([1, 0, 1, 0, 0, 1, 1])
        s = np.array([2, 1, 1, 1, 3, 2, 1])
        curve, auc, ap = ranking_curve(y, s)
        points = []
        for a, b in itertools.product(itertools.permutations([1, 2, 3, 6]), itertools.permutations([0, 5])):
            points.append(np.r_[0, np.cumsum(y[list(a) + list(b) + [4]])])
        np.testing.assert_allclose(curve, np.mean(points, axis=0))
        self.assertAlmostEqual(auc, roc_auc_score(y, -s))
        self.assertAlmostEqual(ap, average_precision_score(y, -s))
        random = evaluate(y, np.zeros(len(s)))
        self.assertAlmostEqual(random["recall"], 2 / len(s))
        self.assertAlmostEqual(random["auroc"], .5)

    def test_grouped_counts_match_materialized_bootstrap(self):
        rng = np.random.default_rng(220)
        groups = np.tile(np.arange(8), 5)
        y = rng.integers(2, size=len(groups))
        s = rng.integers(6, size=len(groups))
        draws = rng.multinomial(8, np.ones(8)/8, size=150)
        got = weighted_performance(y, s, groups, draws, batch=7)
        for w, (recall, auc) in zip(draws, got):
            sel = np.repeat(np.arange(len(y)), w[groups])
            correct = evaluate(y[sel], s[sel])
            self.assertAlmostEqual(recall, correct["recall"])
            self.assertAlmostEqual(auc, roc_auc_score(y[sel], -s[sel]))

    def test_concordance(self):
        data = pd.DataFrame(dict(h=[-1, 1, 1, -1, 1], b=[1, 2, 3, 4, 5], word=list("aaabb")))
        r = conditional(data, {"v": np.array([1., 1., 2., 5., 4.])}, "word", 1.)
        self.assertEqual((r["pairs"], r["groups"]), (3, 2))
        self.assertAlmostEqual(r["v"], .5)
        self.assertAlmostEqual(r["v_macro"], .375)
        self.assertEqual(conditional(data, {}, "word", .1)["pairs"], 0)

    def test_no_target_response_or_resubstitution(self):
        ref = pd.DataFrame(dict(dataset=["a"] * 4, b=[1., 2., 1., 2.], p=[-2., 2., -2., 1.]))
        ref["h"] = (ref.p + ref.b)/2
        ref["x25"], ref["x50"], ref["x75"] = ref.b, ref.b, ref.p
        qry = ref.drop(columns=["h"]).assign(dataset="b", b_obj=.1, p_obj=.2, delta_other=.03,
                                            area_pct=1., x25=0., x50=0., x75=0.)
        s, fit = all_scores(qry, ref)
        self.assertAlmostEqual(fit["alpha"], .5)
        np.testing.assert_allclose(s["midpoint"], s["transfer_ls"])
        np.testing.assert_allclose(s["generic"], qry.b + .07)
        with self.assertRaises(AssertionError):
            all_scores(qry.assign(h=.5), ref)
        with self.assertRaises(AssertionError):
            all_scores(qry.assign(dataset="a"), ref)


if __name__ == "__main__":
    unittest.main()

"""Small tests of the figure counts, with unequal and empty eligible sets."""
import unittest

from word_rates import count


class WordRates(unittest.TestCase):
    def setUp(self):
        self.scenes = {"a": "paper", "b": "paper", "c": "steel"}
        self.ref = []
        self.hand = []
        for m, blank in zip("xy", [(1, 2, 0), (-1, 1, 1)]):
            for uid, b, p, h in zip("abc", blank, (-1, 0, -1), [(-1, 1), (0, -1), (-1, -1)]):
                self.ref.append(dict(uid=uid, model=m, b=b, p=p))
                for i, w in enumerate(("0052", "0053")):
                    self.hand.append(dict(uid=uid, model=m, writer=w, h=h[i]))

    def rows(self):
        return {r[:3]: r[3:] for r in count(self.scenes, "xy", ["0052","0053"],
                                           reversed(self.ref), reversed(self.hand))}

    def test_same_pool(self):
        r = self.rows()
        self.assertEqual(len(r),12)
        self.assertEqual(r["paper","print","x"], (2,2,1,.5))
        self.assertEqual(r["paper","print","y"], (2,1,0,0.))
        self.assertEqual(r["paper","0052","x"], (2,2,1,.5))
        self.assertEqual(r["paper","0052","y"], (2,1,0,0.))
        self.assertEqual(r["paper","0053","x"], (2,2,1,.5))
        self.assertEqual(r["paper","0053","y"], (2,1,1,1.))
        self.assertEqual(r["steel","0052","x"], (1,0,0,""))
        self.assertEqual(r["steel","0053","y"], (1,1,1,1.))

    def test_missing_version_even_if_ineligible(self):
        del self.hand[4]
        with self.assertRaises(AssertionError):
            self.rows()

    def test_duplicate_version(self):
        self.hand[0] = self.hand[1]
        with self.assertRaises(AssertionError):
            self.rows()


if __name__ == "__main__":
    unittest.main()

"""Check the shortest path to the reported means."""
import contextlib
from fractions import Fraction
import io
import unittest

import quickstart as q


class Example(unittest.TestCase):
    def test_exact_split(self):
        scores = {"a": (0.3,-1.), "b": (0.6,0.1), "c": (0.1,-0.5), "d": (0.3,-0.5)}
        for name, expected in {
            "Blank": [Fraction(1,2),0,1,Fraction(1,2)],
            "Flag": [Fraction(2,3),0,Fraction(2,3),Fraction(2,3)],
            "Flag+blank": [Fraction(1,2),0,1,Fraction(1,2)],
            "Print": [1,0,Fraction(1,2),Fraction(1,2)],
        }.items():
            weights = q.chances(scores, q.RULES[name], 2)
            self.assertEqual([weights[x] for x in "abcd"], expected)

    def test_primary(self):
        for study, numbers in [("scam",[50.23,51.79,58.32,60.29]), ("rta",[43.81,41.89,50.34,54.05])]:
            with contextlib.redirect_stdout(io.StringIO()):
                result=q.compare(study)
            self.assertEqual([round(100*float(x),2) for x in result.values()], numbers)


if __name__=="__main__":
    unittest.main()

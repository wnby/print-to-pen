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


    def test_weights(self):
        for omit, expected in ((None, "-325.00"), ("l14", "+59.00")):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result=q.compare("writers", omit)
            self.assertGreater(result["Print"],result["Flag+blank"])
            self.assertIn(expected+" hits",output.getvalue().splitlines()[-1])

    def test_against_weight_ledger(self):
        import csv
        with (q.RESULTS/"weight_recall.csv").open(encoding="utf8") as f:
            rows=[row for row in csv.DictReader(f) if row["omitted"]=="none"]
        self.assertEqual({row["dataset"] for row in rows}, {"box","fit","rta","scam"})
        for row in rows:
            output=io.StringIO()
            with contextlib.redirect_stdout(output):
                result=q.compare("writers" if row["dataset"]=="box" else row["dataset"])
            tail=output.getvalue().splitlines()[-3].split()
            self.assertEqual(int(tail[2]),int(float(row["failures"])))
            for name,col,cell in zip(q.RULES, ("blank","flag","tier","print"),tail[3:]):
                comparison = float(result[name])
                if row["dataset"] in ("scam","rta") and col=="flag":
                    # analyze.py stores each fractional numerator to 12 significant
                    # digits before weighting.py divides it by the failure count.
                    # Match that precise serialization instead of widening the tolerance.
                    scores,failures=q.inputs(row["dataset"])
                    ratios=[]
                    for m,pool in scores.items():
                        weights=q.chances(pool,q.RULES[name],(len(pool)+4)//5)
                        total=sum(failures[m,i] for i in pool)
                        hits=sum(x*failures[m,i] for i,x in weights.items())
                        ratios.append(float(format(float(hits),".12g"))/total)
                    comparison=q.mean(ratios)
                self.assertAlmostEqual(comparison,float(row["model_"+col]),places=15)
                self.assertEqual(f"{100*float(result[name]):.2f}",f"{100*float(row['model_'+col]):.2f}")
                self.assertEqual(cell,f"{100*float(row['pool_'+col]):.2f}%")
            self.assertEqual(len(tail),7)


if __name__=="__main__":
    unittest.main()

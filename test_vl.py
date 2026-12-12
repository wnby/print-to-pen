"""Checks for the new-model lists and the two separate measurement phases."""
import unittest
from pathlib import Path

from vl_forecast import checked, COLLECTIONS, midranks
from vl_infer import plan, messages, FORECAST, checksum


ROOT = Path(__file__).parent / "results"


class ForecastTests(unittest.TestCase):
    def test_midranks(self):
        self.assertEqual(midranks(dict(a=0,b=-5,c=0,d=1)),dict(a=5,b=2,c=5,d=8))

    def test_choices_change_slots(self):
        prompt = messages("pear","bottle")[0]["content"]
        self.assertEqual(prompt[0], {"type":"image"})
        self.assertIn("A. pear\nB. bottle",prompt[1]["text"])
        self.assertIn("A. bottle\nB. pear",messages("bottle","pear")[0]["content"][1]["text"])

    def test_complete_separate_phases(self):
        self.assertEqual(checksum(ROOT/"vl_forecast.csv"),FORECAST)
        rows = checked(ROOT)
        screen = [(r["uid"],v) for r,v in plan(rows,"screen")]
        rest = [(r["uid"],v) for r,v in plan(rows,"remainder")]
        self.assertEqual((len(screen), len(rest)), (866,5620))
        self.assertFalse(set(screen) & set(rest))
        self.assertEqual(len(set(screen+rest)),3*sum(COLLECTIONS.values()))
        for row,view in plan(rows,"screen"):
            self.assertIn(view,("blank","hand"))
            self.assertLessEqual(int(row["position_p"]), (COLLECTIONS[row["dataset"]]+4)//5)

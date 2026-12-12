"""Small examples for the two geometry conditions."""
import unittest
from fractions import Fraction

import numpy as np

from fit_summary import A, B, compare, group
from verify_fit import expected, percentiles
from writer_policy import assign


def two_views():
    words=["paper","Lines","plants","Hexagons","Squares","computer","Typhoon"]
    scenes=[dict(uid=str(i),word=w) for i,w in enumerate(words)]
    block=assign([dict(uid=r["uid"],b=b,p=p) for r,b,p in zip(
        scenes,[1.,2.,3.,4.,5.,6.,0.],[2.,0.,-1.,-1.,-1.,0.,-3.])])
    box=np.ones((7,2))
    fit=box.copy()
    box[[0,2,3],0]=-1
    fit[[0,2],0]=-1
    fit[4,1]=-1
    fit[6,0]=-1
    return scenes,block,box,fit


class GeometryTests(unittest.TestCase):
    def test_changed_sets(self):
        s,b,x,y=two_views()
        row,_=compare("example",s,b,x,y,"all")
        self.assertEqual((row["box_only"],row["both"],row["fit_only"],row["neither"]),(1,2,1,8))
        self.assertEqual((row["k"],row["n"],row["versions"]),(2,6,12))
        self.assertAlmostEqual(row["switch_rate"],1/6)
        self.assertAlmostEqual(row["fit_hits_print"],4/3)
        self.assertAlmostEqual(row["box_hits_print"],4/3)
        self.assertAlmostEqual(row["fit_gain_blank"],1/9)
        self.assertAlmostEqual(row["box_gain_tier"],-2/9)
        self.assertAlmostEqual(row["change_tier"],1/3)

    def test_empty_and_new_ranks(self):
        s,b,x,y=two_views()
        self.assertFalse(A&B)
        self.assertEqual(len(A|B),12)
        self.assertEqual(group("example",s,b,"A")[0],[0,2,5])
        row,_=compare("example",s,b,x,y,"A")
        self.assertAlmostEqual(row["fit_hits_print"],1)
        self.assertAlmostEqual(row["k"],1)
        row,_=compare("example",s,b,x,np.zeros_like(y),"B")
        self.assertEqual(row["fit_failures"],0)
        self.assertEqual(row["fit_print"],"")
        self.assertEqual(row["change_tier"],"")

    def test_signed_change(self):
        s,b,x,y=two_views()
        y[3,1]=-1
        a,_=compare("example",s,b,x,y,"all")
        z,_=compare("example",s,b,y,x,"all")
        self.assertAlmostEqual(a["change_blank"],-z["change_blank"])
        self.assertEqual((a["fit_only"],a["box_only"]),(z["box_only"],z["fit_only"]))
        self.assertEqual(a["fit_failures"],4)
        self.assertEqual(a["box_failures"],3)
        self.assertAlmostEqual(a["fit_print"],.5)

    def test_fractional_hit(self):
        a={"a":-1,"b":-1,"c":1}
        v={"a":3,"b":1,"c":2}
        self.assertEqual(expected(a,v,Fraction(3,2)),3)
        self.assertEqual(expected(a,v,Fraction(8,3)),Fraction(16,3))
        self.assertEqual(expected(a,v,1),2)

    def test_linear_endpoints(self):
        self.assertEqual(list(percentiles([3])),[3,3])
        self.assertEqual(list(percentiles([50,10])),[11.,49.])


if __name__=="__main__":
    unittest.main()

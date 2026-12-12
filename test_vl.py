"""Checks for the new-model lists and the two separate measurement phases."""
import unittest
from pathlib import Path

from vl_forecast import checked, COLLECTIONS, midranks
from vl_infer import plan, messages, FORECAST, checksum


ROOT = Path(__file__).parent / "results"


class ForecastTests(unittest.TestCase):
    def test_midranks(self):
        self.assertEqual(midranks(dict(a=0,b=-5,c=0,d=1)),dict(a=5,b=2,c=5,d=8))

    def test_quota_ties_and_empty_resample(self):
        import numpy as np
        from vl_summary import performance
        result=performance(np.array([1,0,1]),np.array([1,1,2]),np.array([0,1,0]),
                           np.array([[1,1],[0,2],[2,0]]))
        np.testing.assert_allclose(result,[[3,1,2,.5,.25],[2,1,0,0,np.nan],[4,1,4,1,.25]],equal_nan=True)

    def test_eligibility_is_unknown_when_forecasting(self):
        import numpy as np
        import pandas as pd
        from vl_forecast import KEYS
        from vl_summary import orderings
        source=pd.DataFrame({"position_"+key:[1,2,3] for key in KEYS})
        truth,source_and_target=orderings(source,np.array([-1,0,1]),np.array([2,1,0]),np.array([-1,-1,-1]))
        self.assertEqual(truth.tolist(),[False,False,True])
        self.assertTrue(source_and_target["forecast"][0].all())
        self.assertEqual(source_and_target["within"][0].tolist(),[False,False,True])
        self.assertEqual(source_and_target["forecast"][1]["p"].tolist(),[1,2,3])

    def test_choices_change_slots(self):
        prompt = messages("pear","bottle")[0]["content"]
        self.assertEqual(prompt[0], {"type":"image"})
        self.assertIn("A. pear\nB. bottle",prompt[1]["text"])
        self.assertIn("A. bottle\nB. pear",messages("bottle","pear")[0]["content"][1]["text"])

    def test_option_order_and_nonfinite_input(self):
        import pandas as pd
        from vl_summary import combine
        ids=pd.DataFrame({"uid":["first","second"]})
        frame=pd.DataFrame(dict(uid=["first","second","first","second"],view=["hand"]*4,
                         object_slot=["B","A","A","B"],logit_a=[3,3,1,2],logit_b=[1,0,0,5],
                         top_id=[32,32,32,33],top_logit=[3,3,1,5]))
        result=combine(ids,frame,["hand"])["hand"]
        self.assertEqual(result["A"].tolist(),[1,3])
        self.assertEqual(result["B"].tolist(),[-2,3])
        self.assertEqual(result["both"].tolist(),[-.5,3])
        with self.assertRaises(ValueError):
            combine(ids,frame.iloc[[0,0,2,3]],["hand"])
        frame.loc[0,"logit_b"]=float("nan")
        with self.assertRaises(ValueError):
            combine(ids,frame,["hand"])

    def test_leading_space_does_not_override_the_primary_result(self):
        # Three constructed pairs, with two and one failure respectively.
        # One of the bare-token hand comparisons is a tie.
        from vl_summary import combine, spelling_check, VIEWS
        import pandas as pd
        sub=pd.DataFrame(dict(uid=list("abc"),dataset=["unit"]*3,selected=["1","0","0"]))
        rows=[]
        for i,u in enumerate("abc"):
            for v in VIEWS:
                left=1 if v!="hand" else [-1,-1,1][i]
                right=1 if v!="hand" else [0,1,-1][i]
                for slot in ("A","B"):
                    sign=1 if slot=="A" else -1
                    rows.append(dict(uid=u,view=v,object_slot=slot,logit_a=sign*left,
                                     logit_b=0,bare_a=sign*right,bare_b=0,top_logit=2,top_id=999))
        logs=pd.DataFrame(rows)
        primary=combine(sub,logs,VIEWS)
        a,b=spelling_check(sub,logs,primary)
        self.assertEqual((a["hits"],a["failures"],a["recall"]),(1,2,.5))
        self.assertEqual((b["hits"],b["failures"],b["recall"]),(0,1,0.))
        self.assertEqual((a["changed"],b["changed"]),(3,3))
        self.assertEqual(logs.logit_a.tolist(),[r["logit_a"] for r in rows])
        self.assertEqual(primary["hand"]["both"].tolist(),[-1.,-1.,1.])

    def test_decoder_template_and_expansion(self):
        from verify_vl import expanded, template
        case={"object":"red mug","word":"stool"}
        text=template(case,"B",True)
        self.assertIn("A. stool\nB. red mug",text)
        self.assertTrue(text.endswith("\nAssistant:"))
        expanded_text=expanded(case,"B",True)
        self.assertEqual(expanded_text.count("<image>"),405)
        self.assertEqual(expanded_text.count("<row_"),4)
        self.assertEqual(expanded_text.count("<global-img>"),1)
        self.assertEqual(expanded(case,"A",False).count("<|image_pad|>"),324)

    def test_integer_resampling_against_expansion(self):
        import numpy as np
        from vl_summary import performance
        from verify_clusters import Order
        rng=np.random.default_rng(91)
        for n in (3,41,112):
            idx=rng.integers(0,5,size=n)
            y=rng.integers(0,2,size=n)
            s=rng.integers(0,4,size=n)
            weights=rng.integers(0,4,size=(181,5))
            evaluated=performance(y,s,idx,weights)
            reference=Order(idx,y,s.tolist())
            for w,(size,k,f,hits,rate) in zip(weights,evaluated):
                expanded=np.repeat(np.column_stack([s,y]),w[idx],axis=0)
                self.assertEqual(len(expanded),size)
                self.assertEqual(k,(len(expanded)+4)//5)
                self.assertEqual(f,expanded[:,1].sum())
                if size:
                    cut=sorted(expanded[:,0])[int(k)-1]
                    early=expanded[:,0]<cut
                    exact=expanded[early,1].sum()+(k-early.sum())*expanded[expanded[:,0]==cut,1].mean()
                    self.assertAlmostEqual(exact,hits)
                    self.assertAlmostEqual(reference.count(w,int(k)),hits)
                else:
                    self.assertEqual(hits,0)
                if not f:
                    self.assertTrue(np.isnan(rate))
                else:
                    self.assertAlmostEqual(hits/f,rate)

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

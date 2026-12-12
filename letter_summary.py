"""Estimate order, glyph and interaction contrasts using the original draw matrices."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import load_ledgers, write_table
from bootstrap import weighted_performance
from letter_tiles import ROLES
from metrics import evaluate
from paired_data import MODELS
from project import write_rows
from scope import check_ledger

CONTRASTS = {
    "order":       {"upright":1, "reverse":-1},
    "orientation": {"upright":1, "glyph":-1},
    "difference":  {"glyph":1, "reverse":-1},
    "interaction": {"upright":1, "reverse":-1, "glyph":-1, "mirror":1},
    "reflection":  {"upright":1, "mirror":-1},
    "paired":      {"upright":1, "print":-1},
    "blank":       {"upright":1, "blank":-1}
}


def summarize(root):
    inputs=load_ledgers(root)
    layout=pd.read_csv(root/"letter_layout.csv.gz",keep_default_na=False)
    assert layout.uid.nunique()==len(layout)==2162
    for a,b in [("upright","reverse"),("glyph","mirror")]:
        assert layout[a+"_sha256"].eq(layout[b+"_sha256"]).equals(layout.palindrome.eq(1))
    samples=pd.read_csv(root/"cluster_counts.csv.gz",keep_default_na=False)
    raw,stats,draws,limits=[],[],[],[]
    matrices={}
    for m in MODELS:
        x=pd.read_csv(root/("letter_"+m+".csv.gz"),keep_default_na=False,float_precision="round_trip")
        assert x.model.eq(m).all() and len(x)==len(layout) and x.uid.is_unique
        matrices[m]=x
    for ds,models in inputs.items():
        members={}
        g=layout[layout.dataset.eq(ds)].sort_values("uid").reset_index(drop=True)
        mask=g.palindrome.to_numpy()==1
        assert mask.sum()==(8 if ds=="rta" else 0)
        for m,ref in models.items():
            assert g.uid.equals(ref.uid) and g.word.equals(ref.word)
            src=matrices[m]
            x=check_ledger(src[src.dataset.eq(ds)],ref)
            keep=ref.b.to_numpy()>0
            y=ref.h.to_numpy()[keep]<0
            scores={s:x[s].to_numpy()[keep] for s in ROLES}
            scores.update(blank=ref.b.to_numpy()[keep], print=ref.p.to_numpy()[keep])
            for name,v in scores.items():
                raw.append(dict(dataset=ds,model=m,method=name,**evaluate(y,v)))
            errors=[abs(x[a].to_numpy()[mask]-x[b].to_numpy()[mask])
                    for a,b in (("upright","reverse"),("glyph","mirror"))]
            diff=np.concatenate(errors)
            assert np.isfinite(diff).all()
            zeros=int((diff==0).sum())
            stats.append(dict(dataset=ds,model=m,compared=len(diff),equal=zeros,
                              max_error=diff.max() if len(diff) else None))
            members[m]=(keep,y,scores)
        for group in ("word","object"):
            idx=samples[samples.dataset.eq(ds)&samples.cluster.eq(group)]
            assert np.array_equal(idx.draw.to_numpy(),np.arange(4000))
            classes,ids=np.unique(g.word if group=="word" else ref.object,return_inverse=True)
            weights=np.array([np.fromstring(v,dtype=np.int32,sep=" ") for v in idx.counts])
            assert weights.shape==(4000,len(classes)) and weights.min()>=0
            assert (weights.sum(1)==len(classes)).all()
            weights=np.vstack([np.ones((1,len(classes)),dtype=np.int32),weights])
            panel={}
            for m,(keep,y,scores) in members.items():
                panel[m]={s:weighted_performance(y,v,ids[keep],weights)[:,0] for s,v in scores.items()}
            macro={s:np.mean([panel[m][s] for m in MODELS],axis=0) for s in scores}
            for i in range(4000):
                draws.append(dict(dataset=ds,cluster=group,draw=i,**{s:v[i+1] for s,v in macro.items()}))
            for m,values in dict(**panel,macro=macro).items():
                for name,terms in CONTRASTS.items():
                    delta=sum(w*values[s] for s,w in terms.items())
                    lo,hi=np.quantile(delta[1:],[.025,.975])
                    limits.append(dict(dataset=ds,model=m,cluster=group,comparison=name,draws=4000,
                                       estimate=delta[0],low=lo,high=hi))
            print(ds,group,len(classes),"clusters",flush=True)
    write_table(raw,root/"letter_scores.csv")
    write_table(stats,root/"letter_palindromes.csv")
    write_table(limits,root/"letter_intervals.csv")
    write_rows(draws,root/"letter_draws.csv.gz")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    summarize(p.parse_args().results)

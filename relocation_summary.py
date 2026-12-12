"""Recompute fixed-patch relocation contrasts from the public ledgers."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import load_ledgers, write_table
from bootstrap import SEED, weighted_performance
from metrics import evaluate
from patch_views import ROLES
from scope import check_ledger

# Positive contrasts mean better ranking under the first condition.
CONTRASTS={
    "aligned-matched":{"aligned":1, "matched":-1},
    "aligned-flipped":{"aligned":1, "flipped":-1},
    "aligned-moved":{"aligned":1,"moved":-1},
    "moved-background":{"moved":1,"background":-1},
    "aligned-blank":{"aligned":1,"blank":-1},
    "difference-of-gains":{"aligned":1,"blank":-1,"moved":-1,"background":1},
}


def geometry_table(g):
    x0,y0,x1,y1,dx,dy=[g[c].to_numpy() for c in ("x0","y0","x1","y1","dx","dy")]
    assert ((x0>=0)&(y0>=0)&(x1<=512)&(y1<=512)&(x0<x1)&(y0<y1)).all()
    assert ((x0+x1+dx==512)&(y0+y1+dy==512)).all()
    overlap=np.maximum(0,x1-x0-np.abs(dx))*np.maximum(0,y1-y0-np.abs(dy))
    assert np.array_equal(overlap,g.overlap_pixels)
    assert ((g.inside_l1>0)&(g.inside_l1<=g.total_l1)).all()
    return dict(n=len(g),overlap=(overlap>0).sum(),unmoved=((dx==0)&(dy==0)).sum(),
                median_distance=np.median(np.hypot(dx,dy)),
                change_retained=g.inside_l1.sum()/g.total_l1.sum(),
                median_retained=(g.inside_l1/g.total_l1).median())


def summarize(root,draws=4000):
    panels=load_ledgers(root)
    geometry=pd.read_csv(root/"patch_geometry.csv",keep_default_na=False)
    assert geometry.uid.nunique()==len(geometry)==sum(len(next(iter(d.values()))) for d in panels.values())
    summary, rows, intervals=[],[],[]
    for di,(ds,models) in enumerate(panels.items()):
        g=geometry[geometry.dataset.eq(ds)].sort_values("uid").reset_index(drop=True)
        stats=geometry_table(g)
        summary.append(dict(dataset=ds,**stats))
        print(ds,stats,flush=True)
        inputs={}
        for model,ref in models.items():
            assert ref.uid.equals(g.uid)
            path=root/("patch_"+model+".csv.gz")
            src=pd.read_csv(path,keep_default_na=False,float_precision="round_trip")
            assert len(src)==len(geometry) and src.model.eq(model).all()
            x=check_ledger(src[src.dataset.eq(ds)],ref)
            for sample in ("all","nonoverlap"):
                keep=ref.b.to_numpy()>0
                if sample=="nonoverlap":
                    keep = keep & (g.overlap_pixels.to_numpy()==0)
                y=ref.h.to_numpy()[keep]<0
                scores={col:x[col].to_numpy()[keep] for col in ROLES}
                scores.update(blank=ref.b.to_numpy()[keep],matched=ref.p.to_numpy()[keep])
                for k,s in scores.items():
                    rows.append(dict(dataset=ds,model=model,sample=sample,method=k,
                        decision_gap=int(((s<0)!=(scores["matched"]<0)).sum()),
                        mean_abs_gap=np.abs(s-scores["matched"]).mean(),**evaluate(y,s)))
                if sample=="all":
                    inputs[model]=keep,y,scores
        for gi,col in enumerate(["word","object"]):
            labels,ids=np.unique(next(iter(models.values()))[col],return_inverse=True)
            size=len(labels)
            rng=np.random.default_rng(SEED+100*di+gi)
            weights=rng.multinomial(size,np.ones(size)/size,size=draws).astype(np.int32)
            weights=np.vstack([np.ones((1,size),np.int32),weights])
            perf={}
            for m,(mask,y,scores) in inputs.items():
                perf[m]={k:weighted_performance(y,s,ids[mask],weights) for k,s in scores.items()}
            macro={k:np.mean([b[k] for b in perf.values()],axis=0) for k in scores}
            for model,block in dict(**perf,macro=macro).items():
                for name,terms in CONTRASTS.items():
                    delta=sum(coef*block[k] for k,coef in terms.items())
                    low,high=np.quantile(delta[1:],[.025,.975],axis=0)
                    for j,metric in enumerate(("recall","auroc")):
                        intervals.append(dict(dataset=ds,model=model,cluster=col,draws=draws,
                            metric=metric,comparison=name,estimate=delta[0,j],low=low[j],high=high[j]))
            print(col,"done",flush=True)
    write_table(summary,root/"patch_checks.csv")
    write_table(rows,root/"patch_scores.csv")
    write_table(intervals,root/"patch_intervals.csv")
    print(pd.DataFrame(rows).groupby(["dataset","sample","method"]).recall.mean().unstack().round(5))
    print(pd.DataFrame(intervals).query('model=="macro" and cluster=="word" and metric=="recall"')[
           ["dataset","comparison","estimate","low","high"]].round(5).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    summarize(p.parse_args().results)

"""Analyze the locked ConvNeXt-Base comparison separately from all panels."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

from analyze import load_ledgers, write_table
from bootstrap import SEED, weighted_performance
from certificate import certificate
from exact import filter_exact
from grid_analysis import read_grid, LEVELS
from metrics import budget
from opacity import select, bins, from_scores
from split_search import pilot_rank, select_split

DRAWS=256


def analyze(root):
    source=read_grid(root,"conv",load_ledgers(root))
    q,w,run=[pd.read_csv(root/f"confirmation_{name}.csv.gz",keep_default_na=False,
                         float_precision="round_trip") for name in ("queries","weights","runs")]
    assert len(run)==6
    rows, samples, live, intervals=[],[],[],[]
    for d,(ds,frame) in enumerate(source.items()):
        active=frame.b.to_numpy()>0
        keep=frame[active]
        n=len(keep)
        k=budget(n,20)
        y=keep.h.to_numpy()<0
        F=int(y.sum())
        bits=keep[LEVELS].to_numpy()<0
        v=int((bits[:,:-1]&~bits[:,1:]).any(axis=1).sum())
        b,p=keep.b.to_numpy(),keep.p.to_numpy()
        scores=dict(blank=b,flag=(p>=0).astype(int),flag_blank=b+5*(p>=0),print=p,
                    four=-bits[:,[7,15,23,31]].sum(1),full=bins(bits))
        values={name:float(from_scores(s,k)@y/F) for name,s in scores.items()}
        table=frame.set_index("uid")
        qd=q[q.dataset.eq(ds)]
        assert not qd.duplicated(["method","uid","level"]).any()
        for name in ("blank","full","sample","filter"):
            part=qd[qd.method.eq(name)]
            cols=["b"]+LEVELS
            old=np.array([table.at[r.uid,cols[r.level]] for r in part.itertuples()])
            sign_diffs=int(((part.margin.to_numpy()<0)!=(old<0)).sum())
            delta=float(np.max(np.abs(part.margin.to_numpy()-old)))
            info=dict(dataset=ds,method=name,calls=len(part),sign_differences=sign_diffs,
                      max_margin_drift=delta)
            if name=="blank":
                assert len(part)==len(frame) and part.level.eq(0).all()
                live_mask=part.set_index("uid").loc[frame.uid].margin.to_numpy()>0
                live_ids=frame.uid[live_mask]
                live_y=frame.h.to_numpy()[live_mask]<0
                live.append(dict(**info,rounds=1,first=0,recall="",mass_from_full=""))
            else:
                event,=run[run.dataset.eq(ds)&run.method.eq(name)].itertuples()
                assert event.calls==len(part) and event.rounds==part.step.nunique()
                paid=w[w.dataset.eq(ds)&w.method.eq(name)].set_index("uid").loc[live_ids].prob.to_numpy()
                assert np.isclose(paid.sum(),budget(len(live_ids),20))
                if name=="full":
                    ref=paid
                live.append(dict(**info,rounds=event.rounds,first=event.first,
                                 recall=float(paid@live_y/live_y.sum()),
                                 mass_from_full=float(np.abs(paid-ref).sum()/2)))
        def ask(ix,j):
            return bits[ix,j-1]
        base,c,_=select(n,k,ask)
        assert np.array_equal(base,from_scores(scores["full"],k))
        floor,_=certificate(bits,k)
        r,_=pilot_rank(n,k,32)
        seed=907100+d
        rng=np.random.default_rng(seed)
        local=[]
        for t in range(DRAWS):
            ids=rng.choice(n,32,replace=False)
            if t==0 and np.array_equal(live_mask,active):
                assert all(row==list(ids) for row in [list(map(int,x.split())) for x in
                    run[run.dataset.eq(ds)&run.method.ne("full")].members])
            alt,a=select_split(n,k,ask,ids=ids,rank=r)
            exact,e=filter_exact(n,k,ask,ids=ids)
            assert np.array_equal(base,exact) and floor<=e["calls"]<=c+e["pilot_calls"]+n
            assert e["fallback"] or e["calls"]<=c+e["pilot_calls"]+v
            recall=float(alt@y/F)
            local.append(dict(dataset=ds,trial=t,members=" ".join(map(str,ids)),
                              sample_level=a["first"],filter_level=e["first"],
                              sample_calls=a["calls"],filter_calls=e["calls"],
                              sample_rounds=a["rounds"],filter_rounds=e["rounds"],
                              sample_per_case=a["calls"]/n,filter_per_case=e["calls"]/n,
                              sample_recall=recall,abs_gap=abs(recall-values["full"]),
                              filter_error=float(np.max(np.abs(exact-base))),
                              fallback=e["fallback"],at_full=e["at_full"],
                              sample_changed=int((alt!=base).sum()),mass=float(np.abs(alt-base).sum()/2)))
        samples.extend(local)
        frame_draws=pd.DataFrame(local)
        means=frame_draws[["sample_per_case","filter_per_case","sample_recall","abs_gap","fallback","at_full",
                           "sample_changed","mass","sample_rounds","filter_rounds"]].mean().to_dict()
        row=dict(dataset=ds,n=n,k=k,failures=F,flags=int(bits[:,-1].sum()),
                 overlap=int((bits[:,-1]&y).sum()),coverage=float((bits[:,-1]&y).sum()/F),reversals=v,
                 full_calls=c,full_per_case=c/n,certificate=floor,minimum=floor/n,
                 pilot_draws=DRAWS,max_filter_error=frame_draws.filter_error.max(),**values,**means)
        rows.append(row)
        print({key:round(value,6) for key,value in row.items() if key!="dataset"},flush=True)
        classes,ix=np.unique(frame.word,return_inverse=True)
        m=len(classes)
        rng=np.random.default_rng(SEED+100*d)
        mult=rng.multinomial(m,np.ones(m)/m,size=4000).astype(np.int32)
        draws={name:weighted_performance(y,scores[name],ix[active],mult)[:,0]
               for name in ("print","blank","flag_blank")}
        for ctrl in ("blank","flag_blank"):
            lo,hi=np.quantile(draws["print"]-draws[ctrl],[.025,.975])
            intervals.append(dict(dataset=ds,control=ctrl,draws=4000,cluster="word",
                                  estimate=values["print"]-values[ctrl],low=lo,high=hi))
    for name,data in [("summary",rows),("draws",samples),("live",live),("intervals",intervals)]:
        write_table(data,root/f"confirmation_{name}.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    analyze(p.parse_args().results)

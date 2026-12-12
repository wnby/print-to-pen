"""Follow-up analysis of errors present in both option orders.

The committed quotas and historical rankings stay fixed. Membership in the
failure set is the only change from the main new-model evaluation.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from analyze import write_table
from project import write_rows
from vl_forecast import checked, COLLECTIONS, KEYS
from vl_summary import source, performance


def four(a,b):
    """The four disjoint cells in the order used by the paper."""
    return dict(both=int((a&b).sum()),only_a=int((a&~b).sum()),
                only_b=int((~a&b).sum()),neither=int((~a&~b).sum()))


def events(s):
    out={slot:((s["blank_"+slot]>0)&(s["hand_"+slot]<0)).to_numpy() for slot in ("A","B","both")}
    stable=out["A"]&out["B"]
    assert (out["both"] | ~stable).all()
    return out,stable


def analyze(root,keys=("vl","smol")):
    cases=pd.DataFrame(checked(root)).set_index("uid")
    counts=source(root,"cluster_counts.csv.gz")
    cells,summaries,contrasts,overlap,rep=[],[],[],[],[]
    chosen={}
    for model in keys:
        margins=source(root,model+"_margins.csv.gz").set_index("uid")
        assert margins.index.is_unique and set(margins.index)==set(cases.index)
        for ds,n in COLLECTIONS.items():
            sub=cases[cases.dataset.eq(ds)].sort_index()
            s=margins.loc[sub.index]
            primary=sub.selected.eq("1").to_numpy()
            k=(n+4)//5
            assert primary.sum()==k and np.array_equal(s.selected,primary.astype(int))
            flags,stable=events(s)
            chosen[ds,model]=flags["both"][primary]
            for scope,m in (("selected",primary),("all",np.ones(n,dtype=bool))):
                row=four(flags["A"][m],flags["B"][m])
                assert sum(row.values())==m.sum()
                cells.append(dict(model=model,dataset=ds,scope=scope,n=int(m.sum()),
                                  mean_failures=int(flags["both"][m].sum()),**row))
            f=int(stable.sum())
            entry=dict(model=model,dataset=ds,n=n,k=k,failures=f,uniform=k/n if f else np.nan)
            pos={rule:sub["position_"+rule].to_numpy(int) for rule in KEYS}
            for rule,ranking in pos.items():
                assert np.array_equal(np.sort(ranking),np.arange(1,n+1))
                hits=int(stable[ranking<=k].sum())
                entry["hits_"+rule]=hits
                entry["recall_"+rule]=hits/f if f else np.nan
            assert entry["hits_p"]==cells[-2]["both"]
            summaries.append(entry)
            for group in ("word","object"):
                values,idx=np.unique(sub[group],return_inverse=True)
                d=counts[counts.dataset.eq(ds)&counts.cluster.eq(group)]
                assert np.array_equal(d.draw,np.arange(4000))
                w=np.array([np.fromstring(t,dtype=np.int32,sep=" ") for t in d.counts])
                assert w.shape==(4000,len(values)) and w.min()>=0 and (w.sum(1)==len(values)).all()
                p,b=[performance(stable,pos[rule],idx,w) for rule in ("p","b")]
                assert np.array_equal(p[:,:3],b[:,:3])
                delta=p[:,-1]-b[:,-1]
                good=np.isfinite(delta)
                lo,hi=(np.quantile(delta[good],[.025,.975]) if good.any() else [np.nan,np.nan])
                contrasts.append(dict(model=model,dataset=ds,cluster=group,
                                      estimate=entry["recall_p"]-entry["recall_b"],
                                      low=lo,high=hi,valid=int(good.sum()),undefined=int((~good).sum())))
                for i in range(len(w)):
                    assert p[i,3].is_integer() and b[i,3].is_integer()
                    rep.append(dict(model=model,dataset=ds,cluster=group,draw=i,n=int(p[i,0]),
                                    k=int(p[i,1]),failures=int(p[i,2]),hits_p=int(p[i,3]),
                                    hits_b=int(b[i,3]),delta=format(delta[i],".12g") if good[i] else ""))
    if len(keys)==2:
        for ds in COLLECTIONS:
            c=four(chosen[ds,"vl"],chosen[ds,"smol"])
            overlap.append(dict(dataset=ds,both=c["both"],qwen_only=c["only_a"],
                                smol_only=c["only_b"],neither=c["neither"]))
        write_table(overlap,root/"stability_overlap.csv")
    write_table(cells,root/"stability_cells.csv")
    write_table(summaries,root/"stability_scores.csv")
    write_table(contrasts,root/"stability_intervals.csv")
    write_rows(rep,root/"stability_draws.csv.gz")
    print(len(cells),"cross-tabulations,",len(contrasts),"intervals,",len(rep),"paired draws")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--qwen-only",action="store_true")
    args=p.parse_args()
    analyze(args.results,("vl",) if args.qwen_only else ("vl","smol"))

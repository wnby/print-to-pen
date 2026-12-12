"""Check all order-stable events and resamples with independent scalar ranks."""
from collections import defaultdict
from pathlib import Path
import argparse
import math

from verify_clusters import resamples, quantile
from verify_vl import ranks, read, QUOTA


def match(row,**expected):
    for key,x in expected.items():
        assert (row[key]=="" if x is None else
                math.isclose(float(row[key]),x,abs_tol=1e-10,rel_tol=1e-10)),(key,x,row[key])


def direct(root,model,selected_only=False):
    # Read both option logits directly. The processor and source hashes are
    # independently checked by verify_vl.py. This check does not read margins.
    by_scene=defaultdict(dict)
    for phase in (["screen"] if selected_only else ["screen","remainder"]):
        for r in read(root/(model+"_"+phase+".csv.gz")):
            if r["view"]=="print":
                continue
            sign=1 if r["object_slot"]=="A" else -1
            key=r["object_slot"],r["view"]
            data=by_scene[r["uid"]]
            assert key not in data
            data[key]=sign*(float(r["logit_a"])-float(r["logit_b"]))
    failed={s:set() for s in ("A","B","mean")}
    for u,d in by_scene.items():
        assert len(d)==4
        for slot in ("A","B"):
            if d[slot,"blank"]>0>d[slot,"hand"]:
                failed[slot].add(u)
        if d["A","blank"]+d["B","blank"]>0>d["A","hand"]+d["B","hand"]:
            failed["mean"].add(u)
    assert failed["A"]&failed["B"]<=failed["mean"]
    return set(by_scene),failed


def verify(root,keys,first_only=False):
    cases=ranks(root)
    if not first_only:
        def keyed(name,fields,expected):
            rows=read(root/("stability_"+name+(".csv.gz" if name=="draws" else ".csv")))
            out={tuple(r[x] for x in fields):r for r in rows}
            assert len(rows)==len(out)==expected
            return out
        prefix=["model","dataset"]
        t=2*len(keys)
        cells=keyed("cells",prefix+["scope"],2*t)
        scores=keyed("scores",prefix,t)
        ci=keyed("intervals",prefix+["cluster"],t*2)
        draws=keyed("draws",prefix+["cluster","draw"],t*8000)
    means={}
    for model in keys:
        universe,events=direct(root,model,first_only)
        assert universe=={u for u,r in cases.items() if not first_only or r["selected"]=="1"}
        for ds,(n,k) in QUOTA.items():
            pool=sorted(u for u in cases if cases[u]["dataset"]==ds)
            assert len(pool)==n
            def key(u,rule):
                return int(cases[u][rule]),cases[u]["tie"]
            order={r:sorted(pool,key=lambda u:key(u,r)) for r in ("p","h","b","print_flags","hand_flags")}
            selected=set(order["p"][:k])
            a,b=[events[s]&set(pool) for s in ("A","B")]
            stable=a&b
            means[ds,model]=events["mean"]&selected
            print(model,ds,"selected",len(stable&selected),len((a-b)&selected),
                  len((b-a)&selected),len(selected-(a|b)))
            if first_only:
                continue
            for scope,h in (("selected",selected),("all",set(pool))):
                match(cells[model,ds,scope],n=len(h),both=len(h&stable),only_a=len(h&(a-b)),
                      only_b=len(h&(b-a)),neither=len(h-a-b),mean_failures=len(h&events["mean"]))
            f=len(stable)
            summary=scores[model,ds]
            match(summary,failures=f,n=n,k=k,uniform=(k/n if f else None))
            hits={r:len(set(items[:k])&stable) for r,items in order.items()}
            for r,m in hits.items():
                match(summary,**{"hits_"+r:m,"recall_"+r:(m/f if f else None)})
            for group in ("word","object"):
                labels=[cases[u][group] for u in pool]
                ranks_by_rule={r:[key(u,r) for u in pool] for r in ("p","b")}
                diffs=[]
                batches=resamples(root,ds,group,labels,labels,[u in stable for u in pool],ranks_by_rule)
                for j,(count,cut,total,rec) in enumerate(batches):
                    if total:
                        m1,m0=[round(rec[r]*total) for r in ("p","b")]
                        delta=(m1-m0)/total
                        diffs.append(delta)
                    else:
                        m1=m0=0
                        delta=None
                    match(draws.pop((model,ds,group,str(j))),n=count,k=cut,failures=total,
                          hits_p=m1,hits_b=m0,delta=delta)
                match(ci[model,ds,group],estimate=((hits["p"]-hits["b"])/f if f else None),
                      valid=len(diffs),undefined=4000-len(diffs),
                      low=quantile(diffs,.025) if diffs else None,high=quantile(diffs,.975) if diffs else None)
    if first_only:
        return
    assert not draws
    if len(keys)==2:
        overlaps=keyed("overlap",["dataset"],2)
        for ds,(n,k) in QUOTA.items():
            q,s=means[ds,"vl"],means[ds,"smol"]
            match(overlaps[ds,],both=len(q&s),qwen_only=len(q-s),smol_only=len(s-q),neither=k-len(q|s))
    print("Checked option stability, all five rankings and",len(keys)*16000,"paired draws")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path,nargs="?",default=Path("results"))
    p.add_argument("--qwen-only",action="store_true")
    p.add_argument("--screen-only",action="store_true")
    a=p.parse_args()
    verify(a.results,("vl",) if a.qwen_only else ("vl","smol"),a.screen_only)

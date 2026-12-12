"""Sensitivity of the issued lists to scan geometry. See workflow/fit.md."""
import argparse
import math
from pathlib import Path

import numpy as np

from project import write_rows
from reuse import eligible, specific
from writer_policy import assign
from writer_sources import csv_bytes, require
from writers import DRAWS, METHODS, MODELS, SEEDS, multiplicities, read, read_panel, replay

A = frozenset("paper computer transistors Typhoon plants".split())
B = frozenset("Lines Triangles Squares Pentagons Hexagons shadows steel".split())


def group(key, scenes, block, group_id):
    """Subset rankings depend on the two earlier endpoints only."""
    words={"all":A|B, "A":A, "B":B}[group_id]
    use=[j for j,s in enumerate(scenes) if s["word"] in words and float(block[j]["b"])>0]
    selected=[scenes[j] for j in use]
    rows=[dict(uid=block[j]["uid"],b=float(block[j]["b"]),p=float(block[j]["p"])) for j in use]
    if group_id=="all":
        policy=[block[j] for j in use]
    else:
        policy=assign(rows)
    u=np.array([[float(r[name+"_weight"]) for name in METHODS] for r in policy])
    k=(len(use)+4)//5
    require(len(use)>0 and np.allclose(u.sum(axis=0),k,atol=1e-8,rtol=0),"Group quota")
    require(((u>=0)&(u<=1)).all() and all(int(r["k"])==k for r in policy),"Invalid ranks")
    return use,u,selected,rows


def compare(key,scenes,block,box,fit,group_id):
    indices,u,cases,rank=group(key,scenes,block,group_id)
    x,y=box[indices]<0,fit[indices]<0
    n=len(indices)
    row=dict(model=key,group=group_id,n=n,k=(n+4)//5,versions=x.size,
             box_only=int((x&~y).sum()),both=int((x&y).sum()),fit_only=int((y&~x).sum()),
             neither=int((~x&~y).sum()),switch_rate=float((x!=y).mean()))
    inputs=[]
    for tag,observed in (("box",x),("fit",y)):
        total=int(observed.sum())
        row[tag+"_failures"]=total
        by_person=observed.T@u
        for i,method in enumerate(METHODS):
            hits=float(by_person[:,i].sum())
            row[tag+"_hits_"+method]=hits
            row[tag+"_"+method]=hits/total if total else ""
        for reference in ("blank","tier"):
            row[tag+"_gain_"+reference]=(row[tag+"_print"]-row[tag+"_"+reference]) if total else ""
        inputs.append(dict(cases=cases,f=observed.sum(1),denominators=observed.sum(0),hits=by_person,
                           b=np.array([r["b"] for r in rank]),p=np.array([r["p"] for r in rank])))
    for m in ("blank","tier"):
        a,b=row["fit_gain_"+m],row["box_gain_"+m]
        row["change_"+m]=a-b if a!="" and b!="" else ""
    return row,inputs


def resample(rows,pairs,scenes,people):
    data,intervals=[],[]
    for axis,seed in SEEDS.items():
        levels=people if axis=="writer" else sorted(set(s[axis] for s in scenes))
        counts=multiplicities(seed,len(levels))
        box,fit=[np.stack([replay(pair[i],axis,levels,counts) for pair in pairs]).mean(axis=0)
                 for i in (0,1)]
        z=np.hstack((box,fit,fit-box))
        names=[v+"_"+m for v in ("box_gain","fit_gain","change") for m in ("blank","tier")]
        ok=np.all(np.isfinite(z),axis=1)
        require(ok.any(),"No common valid draws")
        for j,v in enumerate(z):
            fields={nm:float(val) if ok[j] else "" for nm,val in zip(names,v)}
            data.append(dict(axis=axis,trial=j,counts=" ".join(map(str,counts[j])),**fields))
        for j,name in enumerate(names):
            point=math.fsum(r[name] for r in rows)/len(rows)
            lo,hi=np.quantile(z[ok,j],[.025,.975],method="linear")
            intervals.append(dict(axis=axis,contrast=name,seed=seed,clusters=len(levels),
                                  draws=DRAWS,omitted=int((~ok).sum()),
                                  estimate=point,low=float(lo),high=float(hi)))
    return data,intervals


def run(root):
    stream=iter(read(root,"fit_hand.csv.gz"))
    layout={(r["word"],r["writer"]):int(r["identical"]) for r in read(root,"fit_patches.csv")}
    summaries,groups,pairs,costs,control=[],[],[],[],[]
    for key,scenes,people,block,data in read_panel(root):
        require(set(s["word"] for s in scenes)==A|B and not A&B,"Word partition")
        second=np.empty_like(data)
        unchanged=np.empty_like(data,dtype=bool)
        for j,s in enumerate(scenes):
            for i,w in enumerate(people):
                row=next(stream)
                require((row["model"],row["uid"],row["writer"])==(key,s["uid"],w),"Paired order")
                second[j,i]=float(row["h"])
                unchanged[j,i]=bool(layout[s["word"],w])
        require(np.isfinite(second).all(),"Nonfinite score")
        gap=np.abs(data[unchanged]-second[unchanged])
        control.append(dict(model=key,versions=int(unchanged.sum()),changes=int(
            np.sum((data[unchanged]<0)!=(second[unchanged]<0))),
            max_abs_margin_change=float(gap.max()) if gap.size else ""))
        for subset in ("all","A","B"):
            record,inputs=compare(key,scenes,block,data,second,subset)
            groups.append(record)
            if subset=="all":
                summaries.append(record)
                pairs.append(inputs)
        for tag,response in (("box",data),("fit",second)):
            obs=eligible(key,scenes,people,block,response)
            plan,_,_=specific(obs,sizes=(32,))
            costs.extend(dict(render=tag,**rec) for rec in plan)
    require(next(stream,None) is None and len(summaries)==len(MODELS),"Unexpected rows")
    draws,intervals=resample(summaries,pairs,scenes,people)
    for name,records in (("summary",groups),("same",control),("cost",costs),("intervals",intervals)):
        (root/("fit_"+name+".csv")).write_bytes(csv_bytes(records))
    write_rows(draws,root/"fit_draws.csv.gz")
    for group_id in ("all","A","B"):
        part=[r for r in groups if r["group"]==group_id]
        for tag in ("box","fit"):
            means=[]
            for method in METHODS:
                vals=[r[tag+"_"+method] for r in part]
                means.append("undefined" if "" in vals else f"{100*np.mean(vals):.3f}")
            print(group_id,tag,*means)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    run(p.parse_args().results)

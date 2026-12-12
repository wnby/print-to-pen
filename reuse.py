"""Reuse one ranking across a uniform panel of distinct writers.

After checking the blank, a print query and a handwritten review each
cost one. Every ordered panel contributes its numerator and denominator
before division. See workflow/reuse.md for the design.
"""
import argparse
import math
from pathlib import Path

import numpy as np

from project import write_rows
from writer_sources import csv_bytes, require
from writers import read, read_panel, DRAWS, SEEDS, multiplicities


SIZES = (1,2,4,8,16,32)
RULES = ("print","blank","first")
AXES = ("object","word")


def split(scores,slots,people):
    """Return inclusion probabilities for one randomly assigned recipient.

    A remainder is handed to a uniform subset of recipients. The expected
    inclusion of any member of a score tie is therefore the share of all
    copies of that group that can fit, clipped to [0,1].
    """
    scores=np.asarray(scores)
    require(0<=slots<=len(scores)*people and people>=0,"Infeasible quota")
    if not people:
        return np.zeros(len(scores))
    order=np.sort(scores)
    start=np.searchsorted(order,scores,"left")
    end=np.searchsorted(order,scores,"right")
    answer=np.clip((slots-people*start)/(people*(end-start)),0.,1.)
    require(abs(float(answer.sum())*people-slots)<1e-8,"Missing reviews")
    return answer


def eligible(key,scenes,writers,block,data):
    chosen=np.array([float(r["b"])>0 for r in block])
    return dict(key=key,ids=writers,scenes=[r for r,ok in zip(scenes,chosen) if ok],
                b=np.array([float(r["b"]) for r in block])[chosen],
                p=np.array([float(r["p"]) for r in block])[chosen],hand=data[chosen])


def design(n,w,rule):
    k=(n+4)//5
    budget=n+w*k
    print_calls=n if rule=="print" else 0
    reference_calls=n if rule=="first" else 0
    remaining=w-int(rule=="first")
    ranking_cost=print_calls+reference_calls
    slots=min(budget-ranking_cost,remaining*n)
    used=slots+ranking_cost
    q,extra=divmod(slots,remaining) if remaining else (0,0)
    return dict(w=w,rule=rule,n=n,k=k,allowance=budget,prints=print_calls,
                reference=reference_calls,recipients=remaining,base=q,extra=extra,
                reviews_after_ranking=slots,spent=used,unused=budget-used)


def specific(pool,sizes=SIZES):
    """Point estimates, conditional first-writer results and allocation map."""
    hand=pool["hand"]
    n,r=hand.shape
    failures=(hand<0).astype(np.int64)
    f=failures.sum(1)
    total=int(f.sum())
    require(total>0 and len(pool["ids"])==r and r>=max(sizes) and min(sizes)>=1 and r>1,"Panel")
    rows,refs,actions=[],[],[]
    for rule in RULES:
        people=range(r) if rule=="first" else (None,)
        ledger={w:dict(model=pool["key"],**design(n,w,rule)) for w in sizes}
        # Each outcome when a sampled writer is first is also a discovery.
        hits={w:[] for w in sizes}
        for j in people:
            if j is None:
                score=pool["p"] if rule=="print" else pool["b"]
                target=f
                person=""
            else:
                score=hand[:,j]
                target=f-failures[:,j]
                person=pool["ids"][j]
            probs={}
            for w in sizes:
                a=ledger[w]
                probs[w]=u=split(score,a["reviews_after_ranking"],a["recipients"])
                found=float(u@target)
                if j is None:
                    hits[w].append(found*w/r)
                else:
                    # Conditional on this reference, each other person has
                    # probability (w-1)/(r-1) of being in the panel.
                    first=int(failures[:,j].sum())
                    hits[w].append(first+found*(w-1)/(r-1))
                    if w==r:
                        refs.append(dict(model=pool["key"],writer=person,first_hits=first,
                                         other_hits=found,hits=first+found,failures=total,
                                         recall=(first+found)/total))
            for i,record in enumerate(pool["scenes"]):
                actions.append(dict(model=pool["key"],rule=rule,writer=person,uid=record["uid"],
                                    **{"u"+str(w):float(probs[w][i]) for w in sizes}))
        for w in sizes:
            x=math.fsum(hits[w])/len(hits[w])
            d=total*w/r
            rows.append(dict(**ledger[w],expected_hits=x,expected_failures=d,recall=x/d))
    return rows,refs,actions


def locate(score,target,ids,mass,slots,people):
    """Count hits by searching cumulative counts across the resampled labels.

    Group every score tie before building prefix counts. Each draw can then
    locate its boundary by binary search on the same ordered score levels.
    Rows with zero total slots contribute zero.
    """
    _,index=np.unique(score,return_inverse=True)
    shape=(int(index.max())+2,mass.shape[1])
    counts=np.zeros(shape,dtype=np.int64)
    wins=counts.copy()
    np.add.at(counts,(index+1,ids),1)
    np.add.at(wins,(index+1,ids),target)
    np.cumsum(counts,0,out=counts)
    np.cumsum(wins,0,out=wins)
    def dot(values,rows):
        return np.einsum("ij,ij->i",mass,values[rows])
    lo=np.zeros(len(mass),dtype=np.int64)
    hi=lo+len(counts)-1
    require(np.all(slots>=0) and np.all(slots<=people*dot(counts,hi)),"Resample budget")
    while np.max(hi-lo)>1:
        mid=(lo+hi)//2
        keep=people*dot(counts,mid)>=slots
        hi=np.where(keep,mid,hi)
        lo=np.where(keep,lo,mid)
    first=dot(counts,lo)
    size=dot(counts,hi)-first
    used=slots-people*first
    require(np.all((used>0)|(slots==0)) and np.all(used<=people*size),"Boundary")
    base=dot(wins,lo)
    return base+(dot(wins,hi)-base)*used/np.maximum(people*size,1)


def on_draws(pool,ids,mass):
    """Rebuild all three schedules at all R writers, conditioning on the scans."""
    hand=pool["hand"]
    fail=(hand<0).astype(np.int64)
    n=mass@np.bincount(ids,minlength=mass.shape[1])
    r=hand.shape[1]
    k=(n+4)//5
    f=fail.sum(1)
    den=mass@np.bincount(ids,weights=f,minlength=mass.shape[1]).astype(np.int64)
    p=locate(pool["p"],f,ids,mass,k*r,r)
    b=locate(pool["b"],f,ids,mass,np.minimum(n+k*r,n*r),r)
    # Sum the R possible reference writers' own discoveries, plus those
    # found from their remaining budgets, then average over references.
    hit=den.astype(float)
    size=np.minimum(k*r,n*(r-1))
    for j in range(r):
        hit+=locate(hand[:,j],f-fail[:,j],ids,mass,size,r-1)
    return np.column_stack([p,b,hit/r])/np.where(den>0,den,np.nan)[:,None]


def intervals(pools,scenes,rows,stored):
    draws,summary=[],[]
    for axis in AXES:
        levels=sorted({r[axis] for r in scenes})
        mass=multiplicities(SEEDS[axis],len(levels))
        require(np.array_equal(mass,stored[axis]),"Not the earlier matched draw stream")
        values=[]
        for pool in pools:
            ids=np.array([levels.index(s[axis]) for s in pool["scenes"]])
            values.append(on_draws(pool,ids,mass))
        avg=np.stack(values).mean(0)
        ok=np.isfinite(avg).all(axis=1)
        require(ok.any(),"No valid draw")
        for trial,row in enumerate(avg):
            draws.append(dict(axis=axis,trial=trial,**{t:float(v) if ok[trial] else ""
                                                     for t,v in zip(RULES,row)}))
        for j,rule in enumerate(RULES[1:],1):
            v=avg[ok,0]-avg[ok,j]
            lo,hi=np.quantile(v,[.025,.975],method="linear")
            def panel(policy):
                a=[r["recall"] for r in rows if r["rule"]==policy and r["w"]==32]
                require(len(a)==6,"Incomplete panel")
                return math.fsum(a)/len(a)
            summary.append(dict(axis=axis,reference=rule,clusters=len(levels),draws=DRAWS,
                                omitted=int((~ok).sum()),estimate=panel("print")-panel(rule),
                                low=float(lo),high=float(hi)))
    return draws,summary


def run(root):
    pools,rows,refs,actions=[],[],[],[]
    for raw in read_panel(root):
        pool=eligible(*raw)
        a,b,c=specific(pool)
        pools.append(pool)
        rows.extend(a)
        refs.extend(b)
        actions.extend(c)
    stored={axis:[] for axis in AXES}
    for q in read(root,"writer_draws.csv.gz"):
        if q["axis"] in stored:
            stored[q["axis"]].append([int(v) for v in q["counts"].split()])
    draws,summary=intervals(pools,raw[1],rows,stored)
    for stem,out in (("policies",rows),("first",refs),("intervals",summary)):
        (root/("reuse_"+stem+".csv")).write_bytes(csv_bytes(out))
    write_rows(actions,root/"reuse_actions.csv.gz")
    write_rows(draws,root/"reuse_draws.csv.gz")
    print("Writers  print   blank   first")
    for w in SIZES:
        print(w,*(round(100*math.fsum(r["recall"] for r in rows if r["rule"]==policy
                                      and r["w"]==w)/6,3) for policy in RULES))
    for s in summary:
        print(s["axis"],s["reference"],*(round(s[k]*100,3) for k in ("estimate","low","high")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("results"))
    run(parser.parse_args().results)

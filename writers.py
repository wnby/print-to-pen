"""Replay the writer-blind priorities and the fully crossed handwriting test.

Within a model, one issued list is applied to every writer. The reported
failure recall pools the resulting numerators and denominators. The outer
mean gives each checkpoint the same weight.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import itertools
import math
from pathlib import Path

import numpy as np

from project import write_rows
from writer_sources import csv_bytes, require


MODELS = ("b32","b16","l14","laion","siglip","siglip2")
METHODS = ("blank","flag","tier","print")
DRAWS = 4000
SEEDS = {"writer":73101, "object":73102, "word":73103}


def read(root,name):
    with (gzip.open if name.endswith(".gz") else open)(root/name,"rt",encoding="utf8",newline="") as f:
        yield from csv.DictReader(f)


def ratio(hit,total):
    return float(hit/total) if total>0 else ""


def weights(scores,k):
    scores = np.asarray(scores)
    require(1<=k<=len(scores), "quota")
    t = np.partition(scores,k-1)[k-1]
    lt = scores<t
    eq = scores==t
    return lt.astype(float) + eq*((k-int(lt.sum()))/int(eq.sum()))


def matched(cases,f,b,p):
    """Equal-weight comparisons within an exact (object, word) cell."""
    cells = defaultdict(list)
    for i,r in enumerate(cases):
        cells[r["object"],r["word"]].append(i)
    count,cb,cp = 0,0.,0.
    for indices in cells.values():
        for i,j in itertools.combinations(indices,2):
            if f[i]==f[j]:
                continue
            high,low = (i,j) if f[i]>f[j] else (j,i)
            count+=1
            cb+=.5 if b[high]==b[low] else float(b[high]<b[low])
            cp+=.5 if p[high]==p[low] else float(p[high]<p[low])
    return dict(pairs=count,concord_blank=ratio(cb,count),concord_print=ratio(cp,count))


def read_panel(root):
    scenes=list(read(root,"writer_scenes.csv"))
    ranks=list(read(root,"writer_ranks.csv.gz"))
    writers=sorted({r["writer"] for r in read(root,"writer_members.csv")})
    require(len(scenes)==len({r["uid"] for r in scenes})==1152 and len(writers)==32,"Panel dimensions")
    names = [r["uid"] for r in scenes]
    require(len(ranks)==6*1152,"All ranks")
    hands = iter(read(root,"writer_hand.csv.gz"))
    for j,key in enumerate(MODELS):
        block=ranks[j*1152:(j+1)*1152]
        require([r["uid"] for r in block]==names and all(r["model"]==key for r in block),"Rank order")
        data=np.empty((1152,32))
        for i,name in enumerate(names):
            for l,w in enumerate(writers):
                q=next(hands)
                require((q["uid"],q["model"],q["writer"])==(name,key,w),"Composite order")
                data[i,l]=float(q["h"])
        require(np.isfinite(data).all(),"Hand margin")
        yield key,scenes,writers,block,data
    require(next(hands,None) is None,"Trailing rows")


def outcome(key,scenes,writers,block,data):
    mask=np.array([float(r["b"])>0 for r in block])
    n=int(mask.sum())
    k=(n+4)//5
    cases=[s for s,ok in zip(scenes,mask) if ok]
    hand=data[mask]
    ranks=[r for r,use in zip(block,mask) if use]
    b,p = [np.array([float(r[t]) for r in ranks]) for t in ("b","p")]
    require(all(int(r["eligible"])==int(g) and int(r["k"])==k and int(r["n"])==n
                for r,g in zip(block,mask)), "Eligibility")
    u=np.array([[float(r[m+"_weight"]) for m in METHODS] for r in ranks])
    require(np.allclose(u.sum(0),k,rtol=0,atol=1e-8) and (u>=0).all() and (u<=1).all(),"Issued masses")
    y=(hand<0).astype(np.int64)
    f=y.sum(1)
    w=len(writers)
    total=int(f.sum())
    require(total>0,"Empty panel denominator")
    prior=np.stack([weights(column,k) for column in hand.T],axis=1)
    other=(prior*(f[:,None]-y)).sum(axis=0)
    blind=weights(-f,k)
    by_writer=y.sum(0)
    hits=y.T @ u
    individual=[]
    for j,writer in enumerate(writers):
        denom=int(by_writer[j])
        row=dict(model=key,writer=writer,n=n,k=k,failures=denom,prior_hits=float(other[j]),
                 prior_denominator=total-denom,prior_recall=ratio(other[j],total-denom))
        for m,a in zip(METHODS,hits[j]):
            row["hits_"+m]=float(a)
            row[m]=ratio(a,denom)
        individual.append(row)
    rec=hits.sum(0)/total
    stats=dict(model=key,n=n,k=k,failures=total,versions=w*n,never=int(np.sum(f==0)),
               varies=int(np.sum((f>0)&(f<w))),always=int(np.sum(f==w)),
               disagree=float(np.mean((2*f*(w-f))/(w*(w-1)))),
               **{m:float(a) for m,a in zip(METHODS,rec)},
               prior=float(other.sum()/((w-1)*total)),fixed_best=float(blind@f/total),
               adaptive_best=float(np.minimum(k,by_writer).sum()/total),
               writers_scored=int(np.sum(by_writer>0)),**matched(cases,f,b,p))
    for m in ("blank","tier"):
        j=METHODS.index(m)
        delta=hits[:,3]-hits[:,j]
        stats["gain_"+m]=float(rec[3]-rec[j])
        stats["win_"+m]=int(np.sum((by_writer>0)&(delta>1e-10)))
        stats["tie_"+m]=int(np.sum((by_writer>0)&(abs(delta)<1e-10)))
    detailed=[dict(model=key,uid=row["uid"],eligible=int(keep),writers=w,word_wins=int(count))
              for row,keep,count in zip(scenes,mask,(data<0).sum(1))]
    return stats,individual,detailed,dict(cases=cases,b=b,p=p,f=f,denominators=by_writer,hits=hits)


def multiplicities(seed,n):
    rng=np.random.Generator(np.random.PCG64(seed))
    ids=rng.integers(n,size=(DRAWS,n))
    return np.stack([np.bincount(r,minlength=n) for r in ids])


def grouped_hits(keys,f,mass,k):
    """Sort once. Rebuild each bootstrap tie from all its copies before truncating."""
    ix=np.lexsort(keys)
    starts=np.empty(len(ix),bool)
    starts[0]=True
    starts[1:]=np.logical_or.reduce([s[ix[1:]]!=s[ix[:-1]] for s in keys])
    blocks=np.flatnonzero(starts)
    counts=mass[:,ix]
    sizes=np.add.reduceat(counts,blocks,axis=1)
    totals=np.add.reduceat(counts*f[ix],blocks,axis=1)
    room=k[:,None]-np.cumsum(sizes,axis=1)+sizes
    taken=np.minimum(np.maximum(room,0),sizes)
    require(np.all(taken.sum(1)==k),"Cluster quotas")
    return np.sum(totals*taken/np.maximum(sizes,1),axis=1)


def replay(pool,axis,levels,mass):
    """Print minus blank and print minus tier for one model in every draw."""
    result=np.full((len(mass),2),np.nan)
    if axis=="writer":
        denominator=mass@pool["denominators"]
        success=mass@pool["hits"][:,[0,2,3]]
    else:
        ids=np.array([levels.index(r[axis]) for r in pool["cases"]])
        b,p,f=[pool[t] for t in ("b","p","f")]
        denominator=np.zeros(len(mass),dtype=np.int64)
        success=np.zeros((len(mass),3))
        for i in range(0,len(mass),64):
            take=slice(i,i+64)
            m=mass[take,:][:,ids]
            k=(m.sum(1)+4)//5
            denominator[take]=m@f
            for j,keys in enumerate(((b,),(b,p>=0),(p,))):
                success[take,j]=grouped_hits(keys,f,m,k)
    ok=denominator>0
    result[ok]=(success[ok,2:]-success[ok,:2])/denominator[ok,None]
    return result


def intervals(pools,scenes,writers,rows):
    draws,summary=[],[]
    for axis,seed in SEEDS.items():
        levels=writers if axis=="writer" else sorted({r[axis] for r in scenes})
        mass=multiplicities(seed,len(levels))
        a=np.stack([replay(pool,axis,levels,mass) for pool in pools])
        v=a.mean(0)
        for j,(counts,d) in enumerate(zip(mass,v)):
            draws.append(dict(axis=axis,trial=j,counts=" ".join(map(str,counts)),
                              blank=float(d[0]) if np.isfinite(d[0]) else "",
                              tier=float(d[1]) if np.isfinite(d[1]) else ""))
        ok=np.isfinite(v).all(axis=1)
        require(ok.any(),"Every draw had an empty denominator")
        for col,key in enumerate(("blank","tier")):
            point=math.fsum(r["gain_"+key] for r in rows)/len(rows)
            lo,hi=np.quantile(v[ok,col],[.025,.975],method="linear")
            summary.append(dict(axis=axis,reference=key,seed=seed,clusters=len(levels),draws=DRAWS,
                                omitted=int((~ok).sum()),estimate=point,low=float(lo),high=float(hi)))
    return summary,draws


def run(root):
    rows,individual,cases,pools=[],[],[],[]
    for inputs in read_panel(root):
        s,i,c,d=outcome(*inputs)
        rows.append(s)
        individual.extend(i)
        cases.extend(c)
        pools.append(d)
    summary,draws=intervals(pools,inputs[1],inputs[2],rows)
    for stem,outputs in (("summary",rows),("individual",individual),("intervals",summary)):
        (root/("writer_"+stem+".csv")).write_bytes(csv_bytes(outputs))
    write_rows(cases,root/"writer_cases.csv.gz")
    write_rows(draws,root/"writer_draws.csv.gz")
    for r in rows:
        print(r["model"],r["n"],r["failures"],r["varies"],
              " ".join(m+" %.3f"%(100*r[m]) for m in (*METHODS,"prior","fixed_best","adaptive_best")))
    for row in summary:
        print(row["axis"],"Print minus",row["reference"],
              *(round(100*row[k],4) for k in ("estimate","low","high")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("results"))
    run(parser.parse_args().results)

"""Recheck exact filtering using terminal bins and prefix certificates.

This independent check uses only the standard library. No selector, numerical
analysis module or certificate implementation is imported.
"""
from collections import defaultdict
import math
from pathlib import Path
import statistics
import sys

from verify_search import DATA, MODELS, records, same
from verify_split import bin_number, requests, rank_target

LEVELS=(32,16,8,4,2,1)


def prefix_cost(bits,cut):
    """Smallest observed certificate of z<=cut, or its negation.

    Read the predicate as a nested Boolean expression. At an AND, a false
    literal suffices to prove false. At an OR, a true literal proves true.
    Otherwise a child may decide the result alone, or need one more literal.
    """
    if cut in (0,33):
        return 0
    lo,hi,j=0,33,32
    chain=[]
    while j!=cut:
        chain.append(j)
        if cut<j:
            hi=j
        else:
            lo=j
        j=(lo+hi)//2
    win=bits[cut-1]
    size=1
    for s in reversed(chain):
        if bits[s-1]==(s<cut):
            win=bits[s-1]
            size=1
        elif win==bits[s-1]:
            size+=1
    return size


def certificate(paths,z,k):
    a,b=sorted(z)[k-1:k+1]
    if a==b:
        amount=0
        for p,c in zip(paths,z):
            if c==a:
                amount+=1 if c==33 else 6
            else:
                amount+=prefix_cost(p,a-1 if c<a else a)
        return amount,a
    return min((sum(prefix_cost(p,t) for p in paths),t) for t in range(a,b))


def vector(z,k):
    m=sorted(z)[k-1]
    prior=sum(t<m for t in z)
    frac=(k-prior)/z.count(m)
    return [frac if t==m else float(t<m) for t in z]


def schedule(paths,z,k,original,j):
    by_level=defaultdict(set)
    groups=[]
    def take(level,ids):
        buf=set(ids)-by_level[level]
        if buf:
            groups.append((level,buf))
            by_level[level].update(buf)
    n=len(z)
    if j==32:
        return list(original.items()),0
    take(j,range(n))
    live={i for i in range(n) if paths[i][j-1]}
    for h in LEVELS:
        if h<=j or len(live)<=k:
            break
        take(h,live)
        live={i for i in live if paths[i][h-1]}
    fallback=int(len(live)<=k)
    assert fallback==int(sum(t<=j for t in z)<=k)
    if fallback:
        for level,items in original.items():
            take(level,items)
    else:
        assert live=={i for i,t in enumerate(z) if t<=j}
        for level,items in original.items():
            if level<j:
                take(level,items)
    return groups,fallback


def check(root):
    def groups(name):
        tab=defaultdict(list)
        for r in records(root,name+".csv"):
            if name!="split_draws" or r["variant"]=="calibrated":
                tab[r["model"],r["dataset"]].append(r)
        return tab
    summary=groups("exact_summary")
    fixed=groups("exact_fixed")
    trial=groups("exact_draws")
    sampled=groups("split_draws")
    target={(model,ds) for model in MODELS for ds in DATA}
    assert set(summary)==set(fixed)==set(trial)==set(sampled)==target
    draws=checked=0
    for model in MODELS:
        ledger=list(records(root,"grid_"+model+".csv.gz"))
        for ds in DATA:
            key=model,ds
            paths=[tuple(float(r[f"g{j:02d}"])<0 for j in range(1,32))+(float(r["p"])<0,)
                   for r in ledger if r["dataset"]==ds and float(r["b"])>0]
            n=len(paths)
            k=(n+4)//5
            v=sum(any(b and not c for b,c in zip(p,p[1:])) for p in paths)
            z=[bin_number(p,32) for p in paths]
            weights=vector(z,k)
            minimum,edge=certificate(paths,z,k)
            base=requests(z,range(n),k,32)
            q=sum(map(len,base.values()))
            assert n<=minimum<=q
            plans={}
            for r in fixed[key]:
                j=int(r["first"])
                assert j not in plans and j in LEVELS
                groups_j,failed=schedule(paths,z,k,base,j)
                cost=sum(len(u) for h,u in groups_j)
                assert cost>=minimum
                assert int(r["skipped"])-int(r["overhead"])==q-cost
                for field,expected in dict(calls=cost,fallback=failed,at_full=int(j==32),n=n,k=k,
                        full_calls=q,prefix=sum(t<=j for t in z),certificate=minimum,boundary=edge,
                        reversals=v,rounds=len(groups_j),rank=0,pilot_calls=0,per_case=cost/n).items():
                    same(r[field],expected)
                plans[j]=(groups_j,failed)
            assert len(plans)==6
            alt={}
            def tag(r):
                return int(r["a"]),int(r["trial"])
            prior={tag(r):r for r in sampled[key]}
            assert len(sampled[key])==len(prior)==len(trial[key])==1024
            assert len(summary[key])==4 and {int(r["a"]) for r in summary[key]}=={16,32,64,128}
            for r in trial[key]:
                a,t=tag(r)
                old=prior.pop((a,t))
                ids=list(map(int,old["members"].split()))
                assert len(ids)==len(set(ids))==a
                rank,_=rank_target(n,k+1,a,"calibrated")
                s=sorted(z[i] for i in ids)[rank-1] if rank<=a else 33
                j=next((u for u in reversed(LEVELS) if u>=s),32)
                pilot=requests(z,ids,rank,32,True) if rank<=a else {}
                P=sum(map(len,pilot.values()))
                groups_j,failed=plans[j]
                counts=[len(u)-len(u.intersection(pilot.get(h,()))) for h,u in groups_j]
                total=P+sum(counts)
                rounds=len(pilot)+sum(c>0 for c in counts)
                assert P<=6*a and minimum<=total<=q+P+(n if failed else v)
                other=int(old["first"])
                if other not in alt:
                    altw=vector([bin_number(p,other) for p in paths],k)
                    alt[other]=(sum(x!=y for x,y in zip(weights,altw)),
                                math.fsum(abs(x-y) for x,y in zip(weights,altw))/2)
                changed,mass=alt[other]
                for field,expected in dict(rank=rank,sampled=s,first=j,pilot_calls=P,calls=total,
                        rounds=rounds,at_full=int(j==32),fallback=failed,per_case=total/n,extra=total-q,
                        saved=1-total/q,over=int(total>q),exceeds_small_bound=int(total>q+P+v),
                        sample_changed=changed,sample_calls=int(old["calls"]),shifted_mass=mass,max_error=0).items():
                    same(r[field],expected)
                draws+=1
                checked+=n
            assert not prior
            for r in summary[key]:
                a=int(r["a"])
                values=[x for x in trial[key] if int(x["a"])==a]
                assert len(values)==256
                rank,p=rank_target(n,k+1,a,"calibrated")
                for field,expected in dict(rank=rank,n=n,k=k,reversals=v,full_calls=q,
                          full_rounds=len(base),certificate=minimum,tail=p,max_error=0,repeats=256).items():
                    same(r[field],expected)
                for col in ("calls","rounds","per_case","saved","at_full","fallback","over",
                            "exceeds_small_bound","pilot_calls","sample_changed","sample_calls","shifted_mass"):
                    same(r[col],statistics.mean(float(x[col]) for x in values))
    print("Checked independent exact-filter costs for",draws,"draws over",checked,
          "eligible case appearances and all 18 certificate minima.")


if __name__=="__main__":
    check(Path(sys.argv[1]) if len(sys.argv)>1 else Path("results"))

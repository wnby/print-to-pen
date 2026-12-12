"""Spend the price of a print screen on more handwritten reviews instead.

The measured objectives and hypothetical prices are specified separately in
workflow/review_cost.md. No failure indicator enters the screening policy.
"""
import argparse
from fractions import Fraction
from itertools import groupby
from pathlib import Path

import numpy as np

from analyze import load_ledgers, write_table
from paired_data import MODELS
from project import write_rows
from verify_search import records

COVER = (0,40,60,80,100)
PRICE = (1,2,5,10,20,50,"limit")


def curve(order, score, outcome):
    """Expected hits at all integer quotas. A tied block has constant slope."""
    hits = [Fraction()]
    for _, group in groupby(order,key=score.__getitem__):
        ids = list(group)
        step = Fraction(sum(int(outcome[i]) for i in ids),len(ids))
        for _ in ids:
            hits.append(hits[-1]+step)
    return hits


def costs(b, p, y, case, tag):
    n = len(b)
    assert n==len(p)==len(y)==len(set(case)) and all(x>0 for x in b)
    k = (n+4)//5
    failures = int(sum(y))
    assert failures>0
    initial = sorted(range(n),key=lambda i:(b[i],case[i]))
    base = curve(initial,b,y)
    points, ledger = [], []
    for coverage in COVER:
        m = (n*coverage+99)//100
        if m:
            subset = initial[:m]
            order = sorted(subset,key=p.__getitem__)
            found = curve(order,p,y)[k]
        else:
            found = base[k]
        j = next(h for h in range(k,n+1) if base[h] >= found)
        extra = j-k
        cut = int(0<m<n and b[initial[m-1]] == b[initial[m]])
        key = dict(**tag,coverage=coverage)
        points.append(dict(**key,n=n,k=k,failures=failures,prints=m,gate_tie=cut,hits=float(found),
                           recall=float(found/failures),match=j,extra=extra,
                           threshold=m/extra if extra else None))
        if not m:
            continue
        for price in PRICE:
            slots = k if price=="limit" else min(n,k+m//price)
            advantage = found-base[slots]
            assert (advantage>0)==(extra>0 and (price=="limit" or price*extra>m))
            ledger.append(dict(**key,price=price,blank_slots=slots,blank_hits=float(base[slots]),
                               print_recall=float(found/failures),blank_recall=float(base[slots]/failures),
                               difference=float(advantage/failures)))
    return points,ledger


def weighted(b,p,y,multiplicity):
    """One gate at 40%, preserving multiplicities at both cutoffs.

    Values and counts arrive in ID order. Sorting once by candidate scores
    just precomputes a comparison order for the retrospective resamples.
    Rows outside each gate have zero mass in the print ranking.
    """
    idx = np.argsort(b,kind="stable")
    y = y[idx].astype(np.int32)
    count = multiplicity[:,idx]
    before = np.cumsum(count,axis=1,dtype=np.int32)-count
    n = count.sum(axis=1,dtype=np.int32)
    quota = (n+4)//5
    cap = (2*n+4)//5
    failures = count@y
    assert np.all(failures>0)
    selected = np.minimum(np.maximum(cap[:,None]-before,0),count)
    assert np.array_equal(selected.sum(axis=1),cap)
    order = np.argsort(p[idx],kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(p[idx][order])!=0)+1]
    selected = selected[:,order]
    counts = np.add.reduceat(selected,starts,axis=1,dtype=np.int32)
    hits = np.add.reduceat(selected*y[order],starts,axis=1,dtype=np.int32)
    unspent = quota[:,None]-np.cumsum(counts,axis=1,dtype=np.int32)+counts
    taken = np.minimum(np.maximum(unspent,0),counts)
    assert np.array_equal(taken.sum(axis=1),quota)
    return np.sum(taken*hits/np.maximum(counts,1),axis=1)/failures


def run(root):
    points, prices, draws, intervals = [],[],[],[]
    history = list(records(root,"cluster_counts.csv.gz"))
    previous = list(records(root,"cluster_metrics.csv.gz"))
    for ds, panels in load_ledgers(root).items():
        marker = len(points)
        for m,df in panels.items():
            data = df.loc[df.b>0]
            p,l = costs(data.b.to_numpy(),data.p.to_numpy(),data.h.to_numpy()<0,
                        data.uid.tolist(),dict(dataset=ds,model=m))
            points.extend(p)
            prices.extend(l)
        baseline = {q:np.mean([r["recall"] for r in points[marker:] if r["coverage"]==q])
                    for q in (0,40,100)}
        for group in ("word","object"):
            def local(rows):
                part = [r for r in rows if r["dataset"]==ds and r["cluster"]==group]
                assert [int(r["draw"]) for r in part]==list(range(4000))
                return part
            counts = np.stack([np.fromstring(r["counts"],dtype=np.int32,sep=" ") for r in local(history)])
            assert np.all(counts>=0) and np.all(counts.sum(axis=1)==counts.shape[1])
            refs = local(previous)
            labels, index = np.unique(panels[MODELS[0]][group],return_inverse=True)
            assert len(labels)==counts.shape[1]
            partial = []
            for m,df in panels.items():
                eligible = df.b.to_numpy()>0
                x = df.loc[eligible]
                ids = index.ravel()[eligible]
                p = x.p.to_numpy()
                y = x.h.to_numpy()<0
                b = x.b.to_numpy()
                partial.append(np.concatenate([weighted(b,p,y,block[:,ids]) for block in np.split(counts,20)]))
            averaged = np.mean(partial,axis=0)
            for i,v in enumerate(averaged):
                draws.append(dict(dataset=ds,cluster=group,draw=i,recall_40=format(v,".12g")))
            for name,q in (("print",100),("blank",0)):
                diff = averaged-np.array([float(r[name+"_recall"]) for r in refs])
                low,high = np.quantile(diff,[.025,.975])
                intervals.append(dict(dataset=ds,cluster=group,contrast="partial-"+name,draws=len(diff),
                                      estimate=baseline[40]-baseline[q],low=low,high=high))
    for key,rows in (("coverage",points),("prices",prices),("intervals",intervals)):
        write_table(rows,root/("review_"+key+".csv"))
    write_rows(draws,root/"review_draws.csv.gz")
    print("Verified price thresholds on",len(prices),"cells,",len(draws),"paired draws.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("results"))
    run(parser.parse_args().results)

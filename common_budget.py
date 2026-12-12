"""Compare blank, partial and full scores at *one* hypothetical allowance.

See workflow/common_budget.md for the timing of this follow-up. Live refers
to the stored score callback only. No network or image inference occurs.
"""
import argparse
from fractions import Fraction
from itertools import groupby
from pathlib import Path

import numpy as np

from analyze import load_ledgers, write_table
from paired_data import MODELS
from project import write_rows
from review_cost import COVER, PRICE
from verify_search import records

NAMES = {0:"blank",40:"partial",100:"full"}
FOCUS = 10


def allocate(blank, uid, coverage, ask):
    """Request exactly the m permitted stored scores, with no outcomes."""
    n = len(blank)
    if n!=len(set(uid)) or n!=len(uid) or not n or coverage not in COVER:
        raise ValueError("Invalid population or coverage")
    if not all(np.isfinite(blank)) or min(blank)<=0:
        raise ValueError("All blanks must be eligible")
    order = sorted(range(n),key=lambda i:(blank[i],uid[i]))
    m = (coverage*n+99)//100
    queried = order[:m]
    responses = list(ask(tuple(queried))) if m else []
    if len(responses)!=m or not all(np.isfinite(responses)):
        raise ValueError("Expected one finite score for each requested case")
    printed = dict(zip(queried,responses))
    groups = []
    for subset, score in ((sorted(queried,key=printed.get),printed),(order[m:],blank)):
        for _, ids in groupby(subset,key=score.__getitem__):
            groups.append(list(ids))
    assert sum(map(len,groups))==n
    return queried,groups


def cut(groups, quota):
    """Uniform inclusion for the last tie within a tier."""
    result = {}
    left = quota
    for group in groups:
        if left<=0:
            break
        count = min(len(group),left)
        p = Fraction(count,len(group))
        result.update(dict.fromkeys(group,p))
        left -= count
    assert left==0
    return result


def point(tag, b, p, uid, y):
    n = len(b)
    k = (n+4)//5
    f = int(sum(y))
    assert f and n==len(y)==len(p)
    stats, by_case = [], []
    for coverage in COVER:
        observed = []

        def ask(ids):
            assert not observed
            observed.extend(ids)
            return [p[i] for i in ids]
        marked, groups = allocate(b,uid,coverage,ask)
        assert observed==marked and len(marked)==len(set(marked))
        gate = set(marked)
        m = len(marked)
        trials = {}
        for price in PRICE:
            cap = k if price=="limit" else min(n,k+(n-m)//price)
            allocation = cut(groups,cap)
            trials[price] = allocation
            hits = sum((v for i,v in allocation.items() if y[i]),Fraction())
            stats.append(dict(**tag,coverage=coverage,price=price,n=n,k=k,failures=f,
                              prints=m,reviews=cap,hits=float(hits),recall=float(hits/f)))
        for i,name in enumerate(uid):
            fields = {"p_"+str(c):str(trials[c].get(i,0)) for c in PRICE}
            by_case.append(dict(**tag,coverage=coverage,uid=name,asked=int(i in gate),**fields))
    return stats,by_case


def weighted_hits(scores,y,mass,slots):
    """Unasked rows have zero mass and cannot displace asked cases."""
    perm = np.argsort(scores,kind="stable")
    starts = np.r_[0,np.flatnonzero(np.diff(scores[perm])!=0)+1]
    sub = mass[:,perm]
    counts = np.add.reduceat(sub,starts,axis=1,dtype=np.int32)
    wins = np.add.reduceat(sub*y[perm],starts,axis=1,dtype=np.int32)
    before = np.cumsum(counts,axis=1,dtype=np.int32)-counts
    take = np.minimum(np.maximum(slots[:,None]-before,0),counts)
    assert np.array_equal(take.sum(axis=1),slots)
    return np.sum(take*wins/np.maximum(counts,1),axis=1)


def resampled(b,p,y,weights):
    """Recompute all relevant sizes after each label draw at price 10."""
    blank = np.argsort(b,kind="stable")
    b,p,y = b[blank],p[blank],y[blank].astype(np.int32)
    w = weights[:,blank]
    n = w.sum(axis=1,dtype=np.int32)
    k = (n+4)//5
    f = w@y
    assert np.all(f>0)
    m = (2*n+4)//5
    cap = np.minimum(n,k+(n-m)//FOCUS)
    gate = np.minimum(np.maximum(m[:,None]-np.cumsum(w,axis=1,dtype=np.int32)+w,0),w)
    assert np.array_equal(gate.sum(axis=1),m) and np.all(cap<=m)
    return np.stack([weighted_hits(b,y,w,np.minimum(n,k+n//FOCUS))/f,
                     weighted_hits(p,y,gate,cap)/f,
                     weighted_hits(p,y,w,k)/f],axis=1)


def run(root):
    history = list(records(root,"cluster_counts.csv.gz"))
    policies, reads, draws, intervals = [], [], [], []
    for ds,panels in load_ledgers(root).items():
        arrays = {}
        for key,df in panels.items():
            assert df.uid.is_monotonic_increasing
            eligible = df[df.b>0]
            b,p = (eligible[z].to_numpy() for z in ("b","p"))
            uid = eligible.uid.tolist()
            y = eligible.h.to_numpy()<0
            arrays[key] = (b,p,y)
            stats, calls = point(dict(dataset=ds,model=key),b,p,uid,y)
            policies.extend(stats)
            reads.extend(calls)
        values = {(r["model"],r["coverage"]):r["recall"] for r in policies
                  if r["dataset"]==ds and r["price"]==FOCUS}
        for group in ("word","object"):
            sub = [r for r in history if r["dataset"]==ds and r["cluster"]==group]
            assert [int(r["draw"]) for r in sub]==list(range(4000))
            weights = np.stack([np.fromstring(r["counts"],sep=" ",dtype=np.int32) for r in sub])
            labels,idx = np.unique(panels[MODELS[0]][group],return_inverse=True)
            assert weights.shape[1]==len(labels) and np.all(weights.sum(axis=1)==len(labels))
            pane = []
            for key,df in panels.items():
                col = idx.ravel()[df.b.to_numpy()>0]
                blocks = [resampled(*arrays[key],part[:,col]) for part in np.split(weights,20)]
                pane.append(np.concatenate(blocks,axis=0))
            avg = np.mean(pane,axis=0)
            for i,row in enumerate(avg):
                draws.append(dict(dataset=ds,cluster=group,price=FOCUS,draw=i,
                                  **{name:format(v,".12g") for name,v in zip(NAMES.values(),row)}))
            for a,z in ((40,0),(40,100),(100,0)):
                diff = avg[:,list(NAMES).index(a)]-avg[:,list(NAMES).index(z)]
                low,high = np.quantile(diff,[.025,.975])
                gains = [values[m,a]-values[m,z] for m in MODELS]
                intervals.append(dict(dataset=ds,cluster=group,price=FOCUS,draws=len(diff),
                                      contrast=NAMES[a]+"-"+NAMES[z],wins=sum(x>0 for x in gains),
                                      ties=sum(x==0 for x in gains),estimate=np.mean(gains),
                                      low=low,high=high))
    write_table(policies,root/"budget_allocation.csv")
    write_table(intervals,root/"budget_intervals.csv")
    write_rows(draws,root/"budget_draws.csv.gz")
    write_rows(reads,root/"budget_actions.csv.gz")
    print(len(policies),"allocations,",len(reads),"case-level rows,",len(draws),"draws,",len(intervals),"intervals.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("results"))
    run(parser.parse_args().results)

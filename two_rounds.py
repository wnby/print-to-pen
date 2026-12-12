"""All fixed one- and two-probe comparisons and a target-informed cost envelope."""
import argparse
from fractions import Fraction as F
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from analyze import eligible_pool, load_ledgers, write_table
from grid_analysis import ALL, LEVELS, MODELS, read_grid
from metrics import budget
from opacity import bins, from_scores


class Rule(NamedTuple):
    first: int
    second: int
    calls: int
    hits: F

    def priority(self):
        return (self.hits, -self.calls, self.first, self.second)


def evaluate(bits, y, k, first, second):
    """Evaluate a fixed pair. If k fits, no second-level decision is needed."""
    assert 1<=k<=len(y)
    if k==len(y):
        # The fixed-probe family always pays for its first probe.
        return Rule(first,second,len(y),F(int(y.sum())))
    remaining = np.arange(len(y))
    slots, found, calls = k, 0, 0
    for idx in (first, second):
        if idx == 0:
            break
        calls += len(remaining)
        yes = bits[remaining,idx-1]
        count = int(yes.sum())
        if count > slots:
            remaining = remaining[yes]
        else:
            found += int(y[remaining[yes]].sum())
            slots -= count
            if not slots:
                return Rule(first,second,calls,F(found))
            remaining = remaining[~yes]
    assert len(remaining) >= slots > 0
    value = found + F(slots * int(y[remaining].sum()), len(remaining))
    return Rule(first,second,calls,value)


def best_mixture(candidates, limit):
    """Upper hull in total calls and expected hits, with an exact dual witness."""
    points = {}
    for r in candidates:
        old = points.get(r.calls)
        if old is None or r.priority() > old.priority():
            points[r.calls] = r

    def slope(a, b):
        return (b.hits-a.hits)/(b.calls-a.calls)

    hull = []
    for cost in sorted(points):
        r = points[cost]
        if hull and r.hits <= hull[-1].hits:
            continue
        while len(hull)>1 and slope(hull[-2],hull[-1]) <= slope(hull[-1],r):
            hull.pop()
        hull.append(r)
    assert limit >= hull[0].calls
    left = right = hull[-1]
    w = price = F(0)
    for a,b in zip(hull,hull[1:]):
        if a.calls <= limit < b.calls:
            left,right = a,b
            w = F(limit-a.calls,b.calls-a.calls)
            price = slope(a,b)
            break
    q = (1-w)*left.calls + w*right.calls
    hits = (1-w)*left.hits + w*right.hits
    assert 0<=w<=1 and q<=limit and price>=0
    assert price*(limit-q)==0
    assert all(r.hits <= hits + price*(r.calls-limit) for r in candidates)
    return left, right, w, q, hits, price


def adjacent(bits,y,k,rules):
    """Conditional diagnostic. Getting the cutoff from all target bins is uncharged."""
    z=bins(bits)
    c=int(np.partition(z,k-1)[k-1])
    a,b=(c,c-1) if c<=32 else (32,0)
    x=rules[a,b]
    # Lexicographic priority descending in the two bits. Zero is a sentinel.
    state=bits[:,a-1].astype(int)*2
    if b:
        state+=bits[:,b-1]
        ideal=np.choose(np.sign(z-c)+1,[3,2,0])
    elif c==33:
        ideal=2*(z<33)
    else:
        ideal=2*(z==1)
    mismatch=state!=ideal
    reversed_path=(bits[:,:-1]&~bits[:,1:]).any(axis=1)
    assert np.all(~mismatch|reversed_path)
    v=from_scores(z,k)
    w=from_scores(-state,k)
    np.testing.assert_array_equal(v,from_scores(-ideal,k))
    mass=float(abs(v-w).sum()/2.)
    assert mass<=mismatch.sum()+1e-8
    assert abs(w@y-float(x.hits))<1e-8
    assert abs((w-v)@y)<=mass+1e-8
    return dict(cutoff=c,adj_first=a,adj_second=b,adj_hits=str(x.hits),
                adj_per_case=x.calls/len(y),adj_recall=float(x.hits/int(y.sum())),
                reversals=reversed_path.sum(),code_changes=mismatch.sum(),
                adj_mass=mass,adj_gap_pp=100*((w-v)@y)/int(y.sum()))


def run(root):
    draws = pd.read_csv(root/"split_draws.csv",keep_default_na=False)
    draws = draws[(draws.variant=="calibrated") & (draws.a==32)]
    curves, summaries = [], []
    primary = load_ledgers(root)
    for model in ALL:
        raw = read_grid(root, model, primary)
        groups = {}
        pools = {}
        for ds in ("scam","rta"):
            panel = "main" if model in MODELS else "extra"
            subset = eligible_pool(raw[ds], LEVELS)
            bits = subset[LEVELS].to_numpy()<0
            y = subset.h.to_numpy()<0
            n,f = len(y), int(y.sum())
            k = budget(n,20)
            meta = dict(panel=panel,dataset=ds,model=model,n=n,failures=f,k=k)
            pools[ds] = meta
            rules = {}
            for j in range(1,33):
                for h in range(33):
                    if j==h:
                        continue
                    r = evaluate(bits,y,k,j,h)
                    rules[j,h]=r
                    curves.append(dict(**meta,first=j,second=h,calls=r.calls,
                                       hit_fraction=str(r.hits),recall=float(r.hits/f)))
            groups[ds]=rules
            pools[ds].update(adjacent(bits,y,k,rules))
        for ds,src in (("scam","rta"),("rta","scam")):
            x = draws[(draws.dataset==ds)&(draws.model==model)]
            assert len(x)==256 and set(x.trial)==set(range(256))
            cap = F(int(x.calls.sum()),len(x))
            n, f = pools[ds]["n"], pools[ds]["failures"]
            chosen = max(groups[src].values(),key=Rule.priority)
            transfer = groups[ds][chosen.first,chosen.second]
            base = groups[ds].values()
            exact = max((r for r in base if r.calls<=cap),key=Rule.priority)
            left,right,w,spent,hits,price = best_mixture(base,cap)
            assert hits>=exact.hits
            sample = float(x.recall.mean())
            summaries.append(dict(**pools[ds],source_first=transfer.first,source_second=transfer.second,
                source_recall=float(transfer.hits/f),source_calls=transfer.calls,source_per_case=transfer.calls/n,
                deterministic_first=exact.first,deterministic_second=exact.second,deterministic_calls=exact.calls,
                deterministic_recall=float(exact.hits/f),budget_calls=str(cap),
                left_first=left.first,left_second=left.second,right_first=right.first,right_second=right.second,
                right_weight=str(w),hits_per_call_slope=str(price),hindsight_hits=str(hits),
                hindsight_calls=str(spent),hindsight_per_case=float(spent/n),hindsight_recall=float(hits/f),
                sample_recall=sample,sample_per_case=float(cap/n),gap_pp=100*(sample-float(hits/f))))
    write_table(curves, root/"two_round_rules.csv")
    write_table(summaries, root/"two_rounds.csv")
    d = pd.DataFrame(summaries)
    cols = ["source_recall","source_per_case","deterministic_recall","hindsight_recall",
            "hindsight_per_case","sample_recall","sample_per_case","gap_pp"]
    print(d.groupby(["panel","dataset"])[cols].mean().round(5).to_string())
    print(len(curves),"settings checked,",len(summaries),"pools")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=Path("results"))
    run(ap.parse_args().results)

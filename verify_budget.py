"""Reconstruct every common-budget comparison using plain Python.

The verification reads only the primary ensemble ledgers, case weights and
saved label multiplicities. It neither imports nor calls the ranking program.
"""
from collections import defaultdict
from fractions import Fraction
from math import ceil
from operator import itemgetter
from pathlib import Path
from statistics import mean
import sys

from verify_search import DATA, MODELS, records, same
from verify_resamples import quantile
from verify_review import ledger

COVERAGES = (0,40,60,80,100)
PRICES = ("1","2","5","10","20","50","limit")


def reference(scores, slots):
    """Compute review probabilities by direct comparison with a cutoff."""
    threshold = sorted(scores.values())[slots-1]
    above = sum(q < threshold for q in scores.values())
    at = sum(q == threshold for q in scores.values())
    chance = Fraction(slots-above,at)
    return {u:chance if q==threshold else int(q<threshold) for u,q in scores.items()}


def rerank(rows, m, slots):
    """Use printed ranks just within the requested block."""
    scores = {r["uid"]:(0,r["p"]) if i<m else (1,r["b"]) for i,r in enumerate(rows)}
    return reference(scores,slots)


def materialize(rows, w):
    expanded = []
    failures = 0
    for j,blank,printed,y in rows:
        if w[j]:
            expanded.extend([(blank,printed,y)]*w[j])
            failures += y*w[j]
    n = len(expanded)
    budget = n+10*ceil(n/5)
    values = []
    for m in (0,ceil(2*n/5),n):
        slots = min(n,(budget-m)//10)
        if m:
            assert slots<=m
            tape = sorted(expanded[:m],key=itemgetter(1))
            field = 1
        else:
            tape,field = expanded,0
        middle = tape[slots-1][field]
        l,h = slots-1,slots
        while l and tape[l-1][field]==middle:
            l-=1
        while h<len(tape) and tape[h][field]==middle:
            h+=1
        hits = sum(r[2] for r in tape[:l]) + sum(r[2] for r in tape[l:h])*(slots-l)/(h-l)
        values.append(hits/failures)
    return values


def verify(root):
    fixed = ledger(root,"review_coverage.csv",("dataset","model","coverage"),60)
    point = ledger(root,"budget_allocation.csv",("dataset","model","coverage","price"),420)
    counts = ledger(root,"cluster_counts.csv.gz",("dataset","cluster","draw"),16000)
    samples = ledger(root,"budget_draws.csv.gz",("dataset","cluster","draw"),16000)
    intervals = ledger(root,"budget_intervals.csv",("dataset","cluster","contrast"),12)
    act = defaultdict(dict)
    for r in records(root,"budget_actions.csv.gz"):
        group = act[r["dataset"],r["model"],r["coverage"]]
        assert r["uid"] not in group
        group[r["uid"]] = r
    assert set(act) == set(fixed)
    compared = 0
    for ds,size in DATA.items():
        pop = defaultdict(list)
        for r in records(root,ds+".csv.gz"):
            if r["prompt"]=="ensemble":
                r.update(b=float(r["b"]),p=float(r["p"]),y=int(float(r["h"])<0))
                pop[r["model"]].append(r)
        assert set(pop)==set(MODELS[:6])
        groups = {}
        for key,raw in pop.items():
            assert len(raw)==size
            group = sorted((r for r in raw if r["b"]>0),key=itemgetter("b","uid"))
            groups[key]=group
            n = len(group)
            f = sum(r["y"] for r in group)
            k = ceil(n/5)
            for percent in COVERAGES:
                entry = ds,key,str(percent)
                m = ceil(n*percent/100)
                observed = act[entry]
                assert {r["uid"] for r in group}==set(observed)
                assert [int(observed[r["uid"]]["asked"]) for r in group]==[1]*m+[0]*(n-m)
                for price in PRICES:
                    u = k if price=="limit" else min(n,(n+k*int(price)-m)//int(price))
                    rec = point[entry+(price,)]
                    assert [int(rec[col]) for col in ("n","k","failures","prints","reviews")]==[n,k,f,m,u]
                    weights = rerank(group,m,u)
                    assert sum(weights.values())==u
                    for i,p in weights.items():
                        assert Fraction(observed[i]["p_"+price])==p
                        compared += 1
                    hits = sum(weights[r["uid"]] for r in group if r["y"])
                    same(rec["hits"],hits)
                    same(rec["recall"],hits/f)
                    if price=="limit" or m==n:
                        same(rec["hits"],fixed[entry]["hits"])
        print(ds,"all point allocations and action records verified.",flush=True)
        for group in ("word","object"):
            labels = sorted({r[group] for raw in pop.values() for r in raw})
            keys = {v:i for i,v in enumerate(labels)}
            basis = [[(keys[r[group]],r["b"],r["p"],r["y"]) for r in rows] for rows in groups.values()]
            diff = defaultdict(list)
            for j in range(4000):
                token = ds,group,str(j)
                w = list(map(int,counts[token]["counts"].split()))
                saved = samples[token]
                assert sum(w)==len(w)==len(keys) and saved["price"]=="10" and min(w)>=0
                scores = [materialize(ordered,w) for ordered in basis]
                a,b,c = [sum(t)/6 for t in zip(*scores)]
                for name,value in zip(("blank","partial","full"),(a,b,c)):
                    same(value,saved[name])
                diff["partial-blank"].append(b-a)
                diff["partial-full"].append(b-c)
                diff["full-blank"].append(c-a)
            for field,values in diff.items():
                out = intervals[ds,group,field]
                first,second = [{"partial":"40","blank":"0","full":"100"}[s] for s in field.split("-")]
                gaps = []
                for key in groups:
                    gaps.append(float(point[ds,key,first,"10"]["recall"])-
                                float(point[ds,key,second,"10"]["recall"]))
                assert int(out["wins"])==sum(g>0 for g in gaps)
                assert int(out["ties"])==gaps.count(0)
                assert out["price"]=="10" and out["draws"]=="4000"
                values.sort()
                same(out["estimate"],mean(gaps))
                same(out["low"],quantile(values,.025))
                same(out["high"],quantile(values,.975))
            print(ds,group,"4000 explicit draws for all three policies.",flush=True)
    print(compared,"case probabilities and 12 intervals checked.")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path("results"))

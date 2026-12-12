"""Plain-Python check of the partial screen, cost comparison and all paired draws."""
from collections import defaultdict
from fractions import Fraction
from math import ceil
from operator import itemgetter
from pathlib import Path
from statistics import mean
import sys

from verify_search import records, MODELS, DATA, same
from verify_resamples import quantile

PRICES = ("1","2","5","10","20","50","limit")
COVER = (0,40,60,80,100)


def top(rows,k,key):
    """Literal tied-cut allocation on a sorted list of input records."""
    if k==0:
        return Fraction()
    cut = rows[k-1][key]
    lo,hi = k-1,k
    while lo and rows[lo-1][key]==cut:
        lo -= 1
    while hi<len(rows) and rows[hi][key]==cut:
        hi += 1
    wins = sum(r["y"] for r in rows[:lo])
    tied = sum(r["y"] for r in rows[lo:hi])
    return wins + Fraction((k-lo)*tied,hi-lo)


def ledger(root,name,fields,expected):
    data = list(records(root,name))
    by = {tuple(r[s] for s in fields):r for r in data}
    assert len(data)==len(by)==expected, name
    return by


def panel(root):
    cells = ledger(root,"review_coverage.csv",("dataset","model","coverage"),60)
    prices = ledger(root,"review_prices.csv",("dataset","model","coverage","price"),336)
    original = {(r["dataset"],r["model"],r["method"]):r for r in records(root,"ranking.csv")
                if r["sample"]=="own" and r["prompt"]=="ensemble"}
    ans = {}
    for ds,size in DATA.items():
        data = defaultdict(list)
        for r in records(root,ds+".csv.gz"):
            if r["prompt"]=="ensemble":
                r.update(y=int(float(r["h"])<0),p=float(r["p"]),b=float(r["b"]))
                data[r["model"]].append(r)
        assert set(data)==set(MODELS[:6])
        for model,all_rows in data.items():
            assert len(all_rows)==len({r["uid"] for r in all_rows})==size
            rows = sorted((r for r in all_rows if r["b"]>0),key=itemgetter("b","uid"))
            n = len(rows)
            k = ceil(n/5)
            f = sum(r["y"] for r in rows)
            baseline = [top(rows,i,"b") for i in range(n+1)]
            assert baseline[-1]==f
            for q in COVER:
                key = ds,model,str(q)
                cell = cells[key]
                m = ceil(q*n/100)
                tied = 0<m<n and rows[m-1]["b"]==rows[m]["b"]
                goal = top(sorted(rows[:m],key=itemgetter("p")),k,"p") if m else baseline[k]
                extra = sum(x<goal for x in baseline[k:])
                for field,v in dict(n=n,k=k,prints=m,gate_tie=int(tied),hits=goal,match=k+extra,
                                    extra=extra,recall=goal/f,failures=f).items():
                    same(cell[field],v)
                if q in (0,100):
                    same(original[ds,model,"print" if q else "blank"]["hits"],goal)
                if extra:
                    same(cell["threshold"],m/extra)
                    assert baseline[k+extra-1]<goal<=baseline[k+extra]
                else:
                    assert not cell["threshold"] and goal<=baseline[k]
                if not m:
                    continue
                for price in PRICES:
                    item = prices[key+(price,)]
                    slot = k if price=="limit" else min(n,(m+k*int(price))//int(price))
                    assert slot==int(item["blank_slots"])
                    same(item["blank_hits"],baseline[slot])
                    same(item["print_recall"],goal/f)
                    same(item["blank_recall"],baseline[slot]/f)
                    same(item["difference"],(goal-baseline[slot])/f)
                    if price!="limit":
                        assert (extra*int(price)>m)==(goal>baseline[slot])
        ans[ds]=data
    return ans,cells


def partial(ordered, weights):
    """Expand literal copies, then select the smallest 40% in a pre-sorted stream."""
    expanded = []
    failures = 0
    for label, p, y in ordered:
        mult = weights[label]
        if mult:
            expanded.extend([(p,y)]*mult)
            failures += y*mult
    k = ceil(len(expanded)/5)
    m = ceil(2*len(expanded)/5)
    chosen = sorted(expanded[:m],key=itemgetter(0))
    cutoff = chosen[k-1][0]
    before = sum(y for p,y in chosen if p<cutoff)
    tied = [y for p,y in chosen if p==cutoff]
    slots = k-sum(p<cutoff for p,y in chosen)
    return (before+sum(tied)*slots/len(tied))/failures


def verify(root):
    data,cells = panel(root)
    print("60 partial-screen points and 336 price comparisons agree.", flush=True)
    key = ("dataset","cluster","draw")
    counts = ledger(root,"cluster_counts.csv.gz",key,16000)
    ref = ledger(root,"cluster_metrics.csv.gz",key,16000)
    draws = ledger(root,"review_draws.csv.gz",key,16000)
    ci = ledger(root,"review_intervals.csv",("dataset","cluster","contrast"),8)
    for ds,panels in data.items():
        for cluster in ("word","object"):
            names = sorted(set(r[cluster] for r in panels["b32"]))
            ix = {s:j for j,s in enumerate(names)}
            ordered = [[(ix[r[cluster]],r["p"],r["y"]) for r in sorted(items,key=itemgetter("b","uid"))
                        if r["b"]>0] for items in panels.values()]
            diffs = {"print":[], "blank":[]}
            for j in range(4000):
                key = ds,cluster,str(j)
                w = list(map(int,counts[key]["counts"].split()))
                assert sum(w)==len(names)==len(w) and min(w)>=0
                rc = sum(partial(items,w) for items in ordered)/6
                same(draws[key]["recall_40"],rc)
                for t in diffs:
                    diffs[t].append(rc-float(ref[key][t+"_recall"]))
            for t,values in diffs.items():
                out = ci[ds,cluster,"partial-"+t]
                assert int(out["draws"])==4000
                values.sort()
                left = mean(float(cells[ds,m,"40"]["recall"]) for m in panels)
                right = mean(float(cells[ds,m,"0" if t=="blank" else "100"]["recall"]) for m in panels)
                same(out["estimate"],left-right)
                same(out["low"],quantile(values,.025))
                same(out["high"],quantile(values,.975))
            print("Verified",ds,cluster,len(values),"draws by explicit replication.",flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path("results"))

"""Validate and summarize the Search / Filter clocks without importing the selectors.

The verifier consumes each recorded transcript in order. Its only use of the
separate opacity grid is for a final sign and margin consistency check. There
is no replacement of live decisions with grid answers.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime
from hashlib import sha256
from io import StringIO
import itertools
import json
from math import comb, isfinite
from pathlib import Path
from statistics import median

from verify_search import DATA, MODELS, records

ROOT = Path(__file__).resolve().parent
ORDER = ("b32", "laion", "b16", "siglip", "siglip2", "rn50", "dc32", "meta16", "l14", "conv")
CAPS = (1, 8, 16, 32, 64, 128, 256, 0)
FILES = ("time_filter", "measure_time", "measure_panel_time", "opacity", "exact",
         "split_search", "confirmation", "dense", "paired_data")


def strict(n, k):
    """Direct survival sum for the rank of a 32-case pilot."""
    terms = [comb(k, x)*comb(n-k, 32-x) for x in range(33)]
    return next(i for i in range(1, 34) if 10*sum(terms[i:]) <= sum(terms))


def batches(widths, cap):
    if cap == 0:
        return len(widths)
    return sum((w+cap-1)//cap for w in widths)


class Reader:
    def __init__(self, calls, eligible):
        self.it = iter(calls)
        self.eligible = eligible
        self.seen = {}
        self.widths = []

    def test(self, subset, level):
        """Read only the uncached portion of the next physical callback."""
        remaining = [u for u in subset if (u,level) not in self.seen]
        if remaining:
            for i in remaining:
                item = next(self.it)
                assert (item["uid"], int(item["level"]), int(item["step"])) == (
                    self.eligible[i], level, len(self.widths)), item
                m = float(item["margin"])
                assert isfinite(m)
                self.seen[i,level] = m
            self.widths.append(len(remaining))
        return [i for i in subset if self.seen[i,level] < 0]

    def refine(self, active, width, k):
        """Split a prefix into equal-width children. Width 33 includes a sentinel."""
        lo = 0
        left = k
        wins = {}
        while width > 1 and 0 < left < len(active)+1:
            if width == 33:
                pivot = 32
            else:
                pivot = lo + width//2
            yes = self.test(active,pivot)
            if len(yes) > left:
                width = pivot-lo
                active = yes
            else:
                wins.update(dict.fromkeys(yes,1.0))
                left -= len(yes)
                active = [i for i in active if i not in wins]
                width -= pivot-lo
                lo = pivot
        if left:
            assert 0 < left <= len(active)
            wins.update(dict.fromkeys(active,left/len(active)))
        return [wins.get(i,0.) for i in range(len(self.eligible))]

    def sample(self, members, rank):
        if rank == 33:
            return 33
        candidates = self.test(members,32)
        if len(candidates) < rank:
            return 33
        edge = 0
        for width in (16, 8, 4, 2, 1):
            stop = edge+width
            yes = self.test(candidates, stop)
            if rank <= len(yes):
                candidates = yes
            else:
                edge = stop
                rank -= len(yes)
                candidates = [i for i in candidates if i not in yes]
        return edge+1

    def read(self, run, seed, redraw=True):
        n = len(self.eligible)
        k = (n+4)//5
        assert int(run["n"]) == n and int(run["k"]) == k
        everyone = list(range(n))
        rank = sampled = pilot = back = 0
        first = 32
        candidates, width = everyone, 33
        if run["method"] == "filter":
            rank = strict(n,k)
            assert int(run["seed"]) == seed and run["rank_misses"] == "1"
            members = [int(x) for x in run["pilot"].split()]
            assert len(members)==len(set(members))==32 and 0<=min(members)<=max(members)<n
            if redraw:
                import numpy as np
                assert members == np.random.Generator(np.random.PCG64(seed)).choice(
                    n, 32, replace=False).tolist()
            sampled = self.sample(members, rank)
            pilot = len(self.seen)
            first = next(j for j in [1,2,4,8,16,32] if j >= min(sampled,32))
            if first < 32:
                for j in [first]+[t for t in [32,16,8,4,2] if t > first]:
                    candidates = self.test(candidates,j)
                    if len(candidates) <= k:
                        back = 1
                        candidates = everyone
                        break
                if not back:
                    width = first
        else:
            assert run["method"] == "search" and run["rank_misses"] == "0"
            assert run["seed"] == run["pilot"] == ""
        w = self.refine(candidates,width,k)
        assert next(self.it,None) is None
        for name, value in dict(rank=rank, sampled=sampled, pilot_calls=pilot, fallback=back,
                                first=first, calls=len(self.seen), rounds=len(self.widths),
                                batches=batches(self.widths,32)).items():
            assert int(run[name]) == value, (name, run, value)
        assert abs(sum(w)-k) < 1.e-8
        return w


def groups(folder, file):
    def tag(r):
        return int(r["trial"]), r["method"]
    for step, members in itertools.groupby(records(folder,file),tag):
        yield step, members


def validate(folder, model, ds, release):
    cfg = json.loads((folder/"config.json").read_bytes())
    assert cfg["checkpoint"] == model and cfg["dataset"] == ds
    assert (cfg["warmup_pairs"], cfg["pairs"], cfg["precision"], cfg["tf32"], cfg["batch"]) == (
        1, 12, "FP32", False, 32)
    assert cfg["timer"] == "perf_counter_ns"
    if release:
        assert "RTX 5060" in cfg["gpu"]
        assert cfg["program"] == {f:sha256((ROOT/(f+".py")).read_bytes()).hexdigest() for f in FILES}
    lock = ("confirmation_inputs" if model == "conv" else
            "inputs" if model in MODELS[:6] else "holdout_inputs")
    assert cfg["revision"] == json.loads((ROOT/(lock+".json")).read_bytes())[model]["revision"]


def audit(root, model, ds, grid, release=True, redraw=True):
    m = ORDER.index(model)
    d = list(DATA).index(ds)
    folder = root/"filter_time"/model/ds
    validate(folder,model,ds,release)
    data = [r for r in grid if r["dataset"] == ds]
    assert len(data) == DATA[ds] and all(r["model"]==model for r in data)
    blank = list(records(folder,"blank.csv.gz"))
    assert len(blank) == len(data) == len({r["uid"] for r in blank})
    eligible, ref = [], []
    audit_stats = Counter()
    max_error = 0.
    for row, item in zip(data,blank):
        assert row["uid"] == item["uid"]
        x, y = float(row["b"]), float(item["margin"])
        assert isfinite(x) and isfinite(y)
        max_error = max(max_error, abs(x-y))
        audit_stats["blank_changes"] += (x>0) != (y>0)
        if y>0:
            eligible.append(item["uid"])
            ref.append(row)
    n = len(eligible)
    events = iter(records(folder,"runs.csv"))
    decisions = groups(folder,"calls.csv.gz")
    weights = groups(folder,"weights.csv.gz")
    pairs, totals = [], {"search":Counter(), "filter":Counter()}
    previous = None
    for i in range(-1,12):
        chain = ("filter","search") if (m+d+i)%2 else ("search","filter")
        seed = 2220000+1000*m+100*d+i
        pair = dict(model=model,dataset=ds,trial=i,first=chain[0])
        chances = {}
        for order,method in enumerate(chain,1):
            r = next(events)
            tag, calls = next(decisions)
            wid, probs = next(weights)
            assert (int(r["trial"]),r["method"]) == tag == wid == (i,method)
            assert int(r["position"]) == order
            ns = int(r["elapsed_ns"])
            assert ns > 0
            stamp = datetime.fromisoformat(r["start_utc"])
            assert previous is None or previous < stamp
            previous = stamp
            stream = Reader(calls,eligible)
            w = stream.read(r,seed,redraw)
            observed = list(probs)
            assert [row["uid"] for row in observed] == eligible
            assert [float(row["prob"]) for row in observed] == w
            chances[method] = w
            audit_stats["weight_entries"] += n
            audit_stats["live_queries"] += len(stream.seen)
            for (j,level), margin in stream.seen.items():
                val = float(ref[j]["p" if level==32 else "g%02d"%level])
                assert isfinite(val)
                max_error = max(max_error,abs(margin-val))
                audit_stats["sign_changes"] += (margin<0) != (val<0)
            for cap in CAPS:
                x = batches(stream.widths,cap)
                if i >= 0:
                    totals[method][cap] += x
            for key in ("elapsed_ns", "calls", "batches", "rounds"):
                pair[method+"_"+key] = int(r[key])
            pair[method+"_widths"] = " ".join(map(str,stream.widths))
            if method=="filter":
                pair.update(fallback=int(r["fallback"]),level=int(r["first"]))
        pair["changed"] = sum(a != b for a,b in zip(chances["search"],chances["filter"]))
        audit_stats["changed_entries"] += pair["changed"]
        pair["time_ratio"] = pair["filter_elapsed_ns"]/pair["search_elapsed_ns"]
        pairs.append(pair)
    for it in (events, decisions, weights):
        assert next(it,None) is None
    keep = pairs[1:]
    def add(method, field):
        return sum(r[method+"_"+field] for r in keep)
    def ratio(field):
        return add("filter",field)/add("search",field)
    def med(method):
        return median(r[method+"_elapsed_ns"] for r in keep)/1e9
    def when_first(method):
        subset = [r for r in keep if r["first"] == method]
        assert len(subset)==6
        return sum(r["filter_elapsed_ns"] for r in subset)/sum(r["search_elapsed_ns"] for r in subset)
    packing = []
    for cap in CAPS:
        a,b = [totals[t][cap] for t in ("search","filter")]
        if cap in (1,32,0):
            field = {1:"calls",32:"batches",0:"rounds"}[cap]
            assert (a,b) == (add("search",field),add("filter",field))
        packing.append(dict(model=model,dataset=ds,capacity=cap or "all",
                            search=a,filter=b,total_ratio=b/a))
    summary = dict(model=model,dataset=ds,n=n,k=(n+4)//5,
                   search_calls=add("search","calls"), filter_calls=add("filter","calls"),
                   query_ratio=ratio("calls"),batch_ratio=ratio("batches"),
                   search_rounds=add("search","rounds")/12,filter_rounds=add("filter","rounds")/12,
                   fallback=sum(r["fallback"] for r in keep),search_median_s=med("search"),
                   filter_median_s=med("filter"),search_ns=add("search","elapsed_ns"),
                   filter_ns=add("filter","elapsed_ns"),median_ratio=median(r["time_ratio"] for r in keep),
                   time_ratio=ratio("elapsed_ns"),wins=sum(r["time_ratio"] < 1 for r in keep),
                   search_first=when_first("search"),filter_first=when_first("filter"),
                   blank_checks=len(blank), max_diff=max_error, **audit_stats)
    return summary,pairs,packing


def output(root, name, rows, verify):
    text = StringIO()
    fieldnames = list(rows[0])
    writer = csv.DictWriter(text,fieldnames=fieldnames,lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k:format(v,".13g") if isinstance(v,float) else v for k,v in r.items()})
    file = root/("filter_time_"+name+".csv")
    buf = text.getvalue().encode()
    if verify:
        assert buf == file.read_bytes(), file
    else:
        file.write_bytes(buf)


def run(args):
    summary, trials, packing = [], [], []
    for key in ORDER:
        if key not in args.only:
            continue
        grid = list(records(args.results,"grid_"+key+".csv.gz"))
        for ds in DATA:
            if ds in args.data:
                r,p,b = audit(args.results,key,ds,grid,not args.portable,args.check_seeds or not args.verify)
                summary.append(r)
                trials.extend(p)
                packing.extend(b)
                print(key, ds, *[round(r[k],4) for k in ("query_ratio","batch_ratio","time_ratio")],
                      "changes",r["sign_changes"],r["changed_entries"],flush=True)
    if set(args.only) == set(ORDER) and set(args.data) == set(DATA):
        for name, rows in (("summary",summary),("pairs",trials),("packing",packing)):
            output(args.results,name,rows,args.verify)
    for field in ("blank_checks","blank_changes","live_queries","sign_changes","weight_entries","changed_entries"):
        print(field, sum(r[field] for r in summary))
    print("Directions by pool",dict(Counter(
        (r["query_ratio"]<1,r["time_ratio"]<1) for r in summary)))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("results"))
    parser.add_argument("--only",nargs="+",choices=ORDER,default=ORDER)
    parser.add_argument("--data",nargs="+",choices=tuple(DATA),default=list(DATA))
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--check-seeds",action="store_true",
                        help="Also regenerate pilot indices with NumPy when verifying")
    parser.add_argument("--portable",action="store_true",
                        help="Permit other GPU models and program digests for a new run.")
    if not __debug__:
        parser.error("Assertions required")
    run(parser.parse_args())

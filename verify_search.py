"""Independent checks of the opacity experiment. Python standard library only.

Run from the project root, or supply a path to the results directory.
No functions from the scoring, selection, or metric modules are imported.
"""
from collections import Counter, defaultdict
import csv
import gzip
import json
from math import isclose, isfinite
from pathlib import Path
import sys

MODELS = ("b32","b16","l14","laion","siglip","siglip2","rn50","dc32","meta16")
PCTS = (5,10,20,40,60,80)
DATA = {"scam":1162,"rta":1000}


def records(root, name):
    opener = gzip.open if name.endswith("gz") else open
    with opener(root / name, "rt", encoding="utf8", newline="") as stream:
        yield from csv.DictReader(stream)


def same(a, b):
    assert isclose(float(a), float(b), abs_tol=1e-9, rel_tol=1e-9), (a, b)


def bit_path(values):
    """Convert decision path to radix digits. 0 precedes 1."""
    if not values[31]:
        return "1"
    digits = "0"
    for width in (16, 8, 4, 2, 1):
        j = (int(digits, 2) * 2 + 1) * width
        digits += "0" if values[j-1] else "1"
    return digits


def score(s, y, k):
    """Grouped ranking with exact hits and AUC including half of tied pairs."""
    cnt, pos = Counter(s), Counter(a for a,b in zip(s,y) if b)
    tp = fp = 0
    area = ap = hits = 0.
    for a in sorted(cnt):
        m, p = cnt[a], pos[a]
        hits += p * min(1., max(0., (k - tp - fp) / m))
        area += (tp + p/2) * (m-p)
        tp += p
        fp += m-p
        ap += p * tp / (tp+fp)
    return {"n":len(s),"failures":tp,"k":k,"hits":hits,"recall":hits/tp,
            "precision":hits/k,"auroc":area/(tp*fp),"ap":ap/tp,"ceiling":min(k,tp)/tp}


def billed(paths, depth, k):
    """Count items in each nonterminal prefix that contains the cutoff."""
    words = Counter(w[:depth+1] for w in paths)
    # If the cutoff ends a group exactly, descendants on both sides can stop.
    total = 0
    for width in range(depth+1):
        prefix = Counter()
        for w,n in words.items():
            prefix[w[:width]] += n
        start = 0
        for pref in sorted(prefix):
            size = prefix[pref]
            if start < k < start+size and pref != "1":
                total += size
            start += size
    return total


def verify_live(root, all_b32):
    full = json.loads((root / "live.json").read_text(encoding="utf8"))
    seen, costs, gaps = set(), Counter(), Counter()
    for row in records(root, "live_queries.csv.gz"):
        ds, uid, stage = row["dataset"], row["uid"], row["policy"]
        j = int(row["level"])
        ident = uid, stage, j
        assert ident not in seen and uid.startswith(ds+"_")
        seen.add(ident)
        assert (j == 0) == (stage == "blank") and 0 <= j <= 32
        answer = int(all_b32[uid][j] < 0)
        costs[ds,stage] += 1
        gaps[ds,stage] += int(answer != int(row["chose_word"]))
    assert len(costs) == 6
    for (ds,stage), n in costs.items():
        assert full[ds][stage]["calls"] == n
        assert full[ds][stage]["bit_disagreements"] == gaps[ds,stage]
    return len(seen), sum(gaps.values())


def check(root):
    depth = {(r["dataset"],r["model"],int(r["pct"]),int(r["depth"])):r
             for r in records(root,"grid_depth.csv")}
    ranks = {(r["dataset"],r["model"],int(r["pct"]),r["method"]):r
             for r in records(root,"grid_ranking.csv")}
    stat = {(r["dataset"],r["model"]):r for r in records(root,"grid_paths.csv")}
    singles = {(r["dataset"],r["model"],int(r["j"])):r for r in records(root,"grid_single.csv")}
    pilot = {(r["dataset"],r["model"],int(r["pilot"])):r for r in records(root,"pilot.csv")}
    bound = {(r["dataset"],r["model"],int(r["pct"]),int(r["j"])):r
             for r in records(root,"bound.csv")}
    groups = len(MODELS) * len(DATA)
    assert (len(depth), len(ranks), len(stat), len(singles), len(pilot), len(bound)) == (
        36*groups, 66*groups, groups, 32*groups, 3*groups, 192*groups)
    all_b32 = {}
    paths_by_pool = {}
    count = 0
    for model in MODELS:
        data = defaultdict(dict)
        for r in records(root,f"grid_{model}.csv.gz"):
            ds, uid = r["dataset"], r["uid"]
            assert r["model"] == model and uid not in data[ds]
            vals = [float(r["b"])] + [float(r[f"g{j:02d}"]) for j in range(1,32)] + [float(r["p"])]
            assert all(isfinite(x) for x in vals + [float(r["h"])])
            data[ds][uid] = vals, float(r["h"]) < 0
            if model == "b32":
                all_b32[uid] = vals
        for ds in DATA:
            assert len(data[ds]) == DATA[ds]
            items = [(v,f) for v,f in data[ds].values() if v[0] > 0]
            y = [f for _,f in items]
            paths = [tuple(x<0 for x in v[1:]) for v,_ in items]
            paths_by_pool[ds, model] = paths
            digits = [bit_path(p) for p in paths]
            z = [33 if d=="1" else 1+int(d,2) for d in digits]
            first = [p.index(True)+1 if any(p) else 33 for p in paths]
            n = len(y)
            expected = stat[ds,model]
            assert int(expected["wrong_bin"]) == sum(a!=b for a,b in zip(z,first))
            assert int(expected["reversed"]) == sum(tuple(sorted(p))!=p for p in paths)
            assert int(expected["full_yes"]) == sum(p[-1] for p in paths)
            methods = {"blank":[v[0] for v,_ in items], "print":[v[32] for v,_ in items],
                       "search":z, "first":first, "count":[-sum(p) for p in paths],
                       "four":[-sum(p[7::8]) for p in paths]}
            for pct in PCTS:
                k = (pct*n+99)//100
                for d in range(6):
                    lev = depth[ds,model,pct,d]
                    got = score([w[:d+1] for w in digits],y,k)
                    for field,value in got.items():
                        same(lev[field], value)
                    same(lev["calls"], billed(digits,d,k))
                    count += 1
                vals = {}
                for j in range(1,33):
                    flags = [p[j-1] for p in paths]
                    v = score([not bit for bit in flags],y,k)
                    vals[j] = v["recall"]
                    if pct == 20:
                        for field, value in v.items():
                            same(singles[ds,model,j][field],value)
                    cert = bound[ds,model,pct,j]
                    errors = sum((level <= j)!=f for level,f in zip(z,flags))
                    same(cert["exceptions"], errors)
                    same(cert["bound"], min(1., (abs(sum(flags)-k)+errors)/sum(y)))
                    same(cert["signed_gap"],got["recall"]-v["recall"])
                    assert abs(float(cert["signed_gap"])) <= float(cert["bound"])+1e-10
                for name in ("full","half","quarter","source","oracle"):
                    lev = int(ranks[ds,model,pct,name]["j"])
                    if name == "oracle":
                        same(vals[lev], max(vals.values()))
                    elif name == "source":
                        other, = set(DATA)-{ds}
                        assert lev == int(ranks[other,model,pct,"oracle"]["j"])
                    else:
                        assert lev == {"full":32,"half":16,"quarter":8}[name]
                    methods[name] = [not p[lev-1] for p in paths]
                for name, order in methods.items():
                    for field,value in score(order,y,k).items():
                        same(ranks[ds,model,pct,name][field],value)
                    count += 1
    points = defaultdict(list)
    trials = {}
    for t in records(root,"pilot_trace.csv.gz"):
        ds,m,a = t["dataset"],t["model"],int(t["pilot"])
        paths=paths_by_pool[ds,m]
        ids=list(map(int,t["members"].split()))
        assert len(set(ids))==len(ids)==a and min(ids)>=0 and max(ids)<len(paths)
        left,right=0,32
        levels=[]
        wins=[]
        for i in range(6):
            level=(left+right)//2 if i else 32
            total=sum(paths[pos][level-1] for pos in ids)
            levels.append(level)
            wins.append(total)
            if i:
                if 5*total<a:
                    left=level
                else:
                    right=level
        assert levels==list(map(int,t["levels"].split())) and wins==list(map(int,t["wins"].split()))
        j=-min((abs(5*w-a),-j) for j,w in zip(levels,wins))[1]
        key=ds,m,a,int(t["trial"])
        assert key not in trials and j==int(t["chosen"])
        trials[key]=j
    for r in records(root,"pilot_draws.csv"):
        ds, m, a, j = r["dataset"], r["model"], int(r["pilot"]), int(r["j"])
        assert trials.pop((ds,m,a,int(r["trial"])))==j
        same(r["recall"], singles[ds,m,j]["recall"])
        same(r["calls"], int(stat[ds,m]["n"]) + 5*a)
        points[ds,m,a].append(float(r["recall"]))
    assert not trials
    for key, r in pilot.items():
        assert len(points[key]) == 256
        same(sum(points[key])/256, r["recall"])
    size, gaps = verify_live(root, all_b32)
    print(f"Verified {count} depth and baseline rows, {len(singles)} single probes, "
          f"{len(bound)} bounds, {sum(map(len,points.values()))} pilot draws.")
    print(f"Checked {size} live queries against the dense grid. Bit disagreements: {gaps}.")


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results"))

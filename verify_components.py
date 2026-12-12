"""Rebuild both changes in ordering from raw scores, using integer clusters and Python tuples."""
import argparse
from bisect import bisect_left, bisect_right
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import fmean

from verify_clusters import quantile, resamples
from verify_score_source import BASE, OTHER, OLD, data, matches, measurements, hits

DEC = ("vl", "smol")
ALL = BASE + OTHER + DEC
SIDES = ("own", "borrowed", "gap")
PARTS = ("tier", "score", "total")


def lookup(path, keys, n):
    items = {}
    for r in data(path):
        key = tuple(r[k] for k in keys)
        assert key not in items
        items[key] = r
    assert len(items) == n, (path, len(items))
    return items


def replica(root, extra, ds, owners, scores):
    # Use the original endpoint files, not the opacity grids, to rebuild the combined list.
    total = {key: 0 for key in owners}
    raw = {m: {} for m in BASE}
    for r in data(root/(ds+".csv.gz")):
        if r["prompt"] == "ensemble":
            u, m = r["uid"], r["model"]
            assert u not in raw[m] and u in total
            raw[m][u] = (float(r["p"]) >= 0, float(r["b"]))
    for m, table in raw.items():
        assert set(table) == set(total)
        ordered = sorted(table.values())
        for u, value in table.items():
            total[u] += 1 + bisect_left(ordered, value) + bisect_right(ordered, value)
    def key(u):
        return total[u], sha256(("print-to-pen:v1:"+u).encode("utf8")).hexdigest()
    for j, u in enumerate(sorted(total, key=key), 1):
        matches(extra[ds,u], twice_sum=total[u], position=j)
        b, p = scores[OLD][u]
        scores[OLD][u] = (b,p,j)


def split(cell, group, mode):
    targets = BASE if group == "initial" else (group,)
    sources = (OLD,) if mode == "aggregate" else BASE
    for name, (a,b) in zip(PARTS, ((1,0),(2,1),(2,0))):
        own = 100*fmean(cell[t][t,a]-cell[t][t,b] for t in targets)
        alt = 100*fmean(cell[t][s,a]-cell[t][s,b] for t in targets for s in sources if s != t)
        yield "own_"+name, own
        yield "borrowed_"+name, alt
        yield "gap_"+name, own-alt


def groups():
    yield "initial", "individual"
    for decoder in DEC:
        for mode in ("aggregate","individual"):
            yield decoder, mode


def endpoints(root):
    base = {(r["dataset"],r["model"]): float(r["recall"]) for r in data(root/"ranking.csv")
            if r["prompt"]=="ensemble" and r["sample"]=="own" and r["method"]=="flag_blank"}
    for key in DEC:
        for r in data(root/(key+"_scores.csv")):
            if r["scope"]=="within" and r["slot"]=="both" and r["rule"]=="flag_blank":
                base[r["dataset"],key] = float(r["recall"])
    assert len(base)==16
    return base


def verify(root, folder):
    ref, scores = measurements(root, DEC)
    tiers = endpoints(root)
    extra = lookup(folder/"component_ranks.csv", ["dataset","uid"], 2162)
    by_pair = ["dataset","target","source"]
    reported = lookup(folder/"component_cells.csv", by_pair, 292)
    earlier = lookup(root/"score_source.csv", by_pair, 292)
    by_draw = ["dataset","cluster","target"]
    boot = lookup(folder/"component_draws.csv.gz", by_draw+["mode","draw"], 80000)
    old = lookup(root/"score_source_draws.csv.gz", by_draw+["draw"], 48000)
    limits = lookup(folder/"component_intervals.csv", by_draw+["mode","side","part"], 180)
    balance = lookup(folder/"component_balance.csv", by_draw+["mode"], 20)
    for ds in ("scam","rta"):
        ids = [u for u,r in ref.items() if r["dataset"] == ds]
        replica(root, extra, ds, ids, scores)
        points, reruns = {}, {"word":{}, "object":{}}
        for t in ALL:
            eligible = [u for u in ids if scores[t][u][0] > 0]
            y = [scores[t][u][2] < 0 for u in eligible]
            n, f, k = len(y), sum(y), (len(y)+4)//5
            points[t], orders = {}, {}
            for s in ALL + ((OLD,) if t in DEC else ()):
                source = [scores[s][u] for u in eligible]
                rules = ([v[0] for v in source],
                         [v[2] if s==OLD else (v[1]>=0,v[0]) for v in source],
                         [v[1] for v in source])
                b, c, p = (hits(v, y, k) for v in rules)
                cell = reported[ds,t,s]
                values = dict(n=n,failures=f,k=k,blank_hits=b,print_hits=p)
                matches(cell, **values, tier_hits=c, tier_pp=100*(c-b)/f,
                        score_pp=100*(p-c)/f, total_pp=100*(p-b)/f)
                matches(earlier[ds,t,s], **values, gain_pp=100*(p-b)/f)
                if t==s and t not in OTHER:
                    assert abs(tiers[ds,t]-c/f)<1e-10
                if t not in OTHER and (s in BASE or t==s or s==OLD):
                    for i, rule in enumerate(rules):
                        orders[s,i] = rule
                        points[t][s,i] = (b,c,p)[i]/f
            if orders:
                for name, group in reruns.items():
                    group[t] = resamples(root,ds,name,[ref[u][name] for u in ids],
                                         [ref[u][name] for u in eligible],y,orders)
        for name, group in reruns.items():
            batches = {pair: [] for pair in groups()}
            for i in range(4000):
                row = {t:next(v)[3] for t,v in group.items()}
                for (t,mode), series in batches.items():
                    key = ds, name, t, mode
                    got = boot[(*key,str(i))]
                    if not all(row[x] for x in (BASE if t=="initial" else (t,))):
                        assert all(got[s+"_"+p]=="" for s in SIDES for p in PARTS)
                        continue
                    values = dict(split(row,t,mode))
                    assert all(isfinite(v) for v in values.values())
                    matches(got, **values)
                    if t=="initial" or mode=="aggregate":
                        matches(old[ds,name,t,str(i)],same_pp=values["own_total"],
                                other_pp=values["borrowed_total"],gap_pp=values["gap_total"])
                    series.append(values)
            for (t,mode), series in batches.items():
                estimate = dict(split(points,t,mode))
                difference = [x["gap_tier"]-x["gap_score"] for x in series]
                matches(balance[ds,name,t,mode],
                        difference_pp=estimate["gap_tier"]-estimate["gap_score"],
                        low_pp=quantile(difference,0.025), high_pp=quantile(difference,0.975),
                        valid=len(series),undefined=4000-len(series))
                for key,effect in estimate.items():
                    side, part = key.split("_")
                    runs = [x[key] for x in series]
                    matches(limits[ds,name,t,mode,side,part], effect_pp=effect,
                            low_pp=quantile(runs,0.025),high_pp=quantile(runs,0.975),
                            valid=len(runs), undefined=4000-len(runs))
            assert all(next(g,None) is None for g in group.values())
            print(ds, name, "components match", flush=True)
    print("Verified 2,162 extra ranks, 292 cells, 80,000 draws, 180 intervals, 20 contrasts and 48,000 old total draws.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=Path("results"))
    parser.add_argument("--comparison", type=Path)
    args = parser.parse_args()
    verify(args.results, args.comparison or args.results)

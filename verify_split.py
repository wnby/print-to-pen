"""Audit the variable first split using rank intervals and Python's standard library."""
from collections import defaultdict, Counter
from functools import lru_cache
import json
from math import comb
from pathlib import Path
import statistics
import sys

from verify_search import DATA, MODELS, records, same, score


def bin_number(path, first):
    """Reconstruct the terminal interval for a full path."""
    left, right = 1, 33  # inclusive
    j = first
    while left != right:
        if path[j - 1]:
            right = j
        else:
            left = j + 1
        j = (left + right - 1) // 2
    return left


def requests(keys, ids, k, first, order_statistic=False):
    """Terminal bins imply which comparisons must be made at each level.

    A pilot needs the actual order statistic even if a split fits exactly.
    Ordinary top-k review can stop at an exact fit.
    """
    histogram = Counter(keys[i] for i in ids)
    cdf = [0]
    for j in range(1, 34):
        cdf.append(cdf[-1] + histogram[j])
    lo, hi = 0, 33
    j = first
    result = {}
    while hi - lo > 1:
        members = {idx for idx in ids if lo < keys[idx] <= hi}
        assert members and j not in result
        result[j] = members
        if cdf[j] == k and not order_statistic:
            break
        if cdf[j] >= k:
            hi = j
        else:
            lo = j
        j = (lo + hi) // 2
    return result


@lru_cache(None)
def rank_target(n, k, a, variant):
    if variant == "empirical":
        return (k*a-1)//n+1, None
    assert variant == "calibrated"
    denom = comb(n, a)
    for r in range(1, a+2):
        tail = sum(comb(k-1, i) * comb(n+1-k, a-i) for i in range(r, a+1))
        if tail * 10 <= denom:
            return r, tail/denom
    raise AssertionError


def check(root, models=MODELS):
    def grouped(filename):
        out = defaultdict(list)
        for row in records(root, filename + ".csv"):
            out[row["model"], row["dataset"]].append(row)
        return out

    fixed = grouped("split_fixed")
    samples = grouped("split_draws")
    stats = grouped("split_pilot")
    variants = grouped("split_comparisons")
    report = json.loads((root / "live_split.json").read_text(encoding="utf8"))
    live = list(records(root, "live_split_queries.csv.gz"))
    assert set(fixed) == set(samples) == set(stats) == set(variants) == {
        (m, ds) for m in models for ds in DATA}
    n_draw = live_total = 0
    columns = [f"g{j:02d}" for j in range(1, 32)] + ["p"]
    for model in models:
        grid = list(records(root, "grid_" + model + ".csv.gz"))
        for ds, total in DATA.items():
            pool = sorted((x for x in grid if x["dataset"] == ds), key=lambda r:r["uid"])
            assert len(pool) == total
            valid = [x for x in pool if float(x["b"]) > 0]
            paths = [[float(r[c]) < 0 for c in columns] for r in valid]
            y = [float(r["h"]) < 0 for r in valid]
            n, k = len(valid), (len(valid)+4)//5
            rev = sum(any(a > b for a,b in zip(d,d[1:])) for d in paths)
            ref = [bin_number(d, 32) for d in paths]
            score0 = score(ref, y, k)["recall"]
            all_rows = {int(row["first"]):row for row in fixed[model,ds]}
            assert set(all_rows) == set(range(1, 33))
            bills = {}
            for j, row in all_rows.items():
                vals = [bin_number(d, j) for d in paths]
                bills[j] = requests(vals, range(n), k, j)
                count = sum(map(len, bills[j].values()))
                recall = score(vals, y, k)["recall"]
                changed = sum(a != b for a,b in zip(vals, ref))
                assert abs(recall - score0)*sum(y) <= changed + 1e-7 and changed <= rev
                pos = sum(x <= j for x in vals)
                for field, value in dict(n=n,quota=k,failures=sum(y),reversals=rev,positives=pos,
                         changed=changed,under=int(j<32 and pos<k),recall=recall,gap=recall-score0,
                         calls=count,per_case=count/n,rounds=len(bills[j])).items():
                    same(row[field], value)
            other, = set(DATA)-{ds}
            least = lambda rows: int(min(rows, key=lambda d:(int(d["calls"]),-int(d["first"])))["first"])
            expected = dict(full=32, half=16, quarter=8, least=least(fixed[model,ds]),
                            source=least(fixed[model,other]))
            assert len(variants[model,ds]) == len(expected)
            for rr in variants[model,ds]:
                j = expected[rr["rule"]]
                assert all(rr[key] == val for key,val in all_rows[j].items())
            totals = defaultdict(list)
            costs = int(all_rows[32]["calls"])
            for row in samples[model, ds]:
                n_draw += 1
                a, variant = int(row["a"]), row["variant"]
                rank, _ = rank_target(n, k, a, variant)
                ids = list(map(int, row["members"].split()))
                assert len(ids) == a and 0 <= ids[0] <= ids[-1] < n and sorted(set(ids)) == ids
                assert int(row["rank"]) == rank
                first = min(32, sorted(ref[i] for i in ids)[rank-1])
                assert first == int(row["first"])
                prior = requests(ref, ids, rank, 32, order_statistic=True)
                budget = sum(map(len,prior.values()))
                rounds = len(prior)
                same(row["pilot_calls"], budget)
                for j, members in bills[first].items():
                    new_count = len(members) - len(members.intersection(prior.get(j, ())))
                    budget += new_count
                    rounds += new_count > 0
                base = all_rows[first]
                for key in ("under","positives","changed","recall","gap"):
                    same(row[key],base[key])
                same(row["abs_gap"],abs(float(base["gap"])))
                same(row["prefix_under"], int(first<32 and sum(v<=first for v in ref)<k))
                same(row["calls"],budget)
                same(row["per_case"],budget/n)
                same(row["rounds"],rounds)
                same(row["saved"],1-budget/costs)
                totals[variant,a].append(row)
                if (model, variant, a, row["trial"]) == ("b32","calibrated",32,"0"):
                    expected_live = {(r["uid"],0):int(float(r["b"])<0) for r in pool}
                    for req in (prior,bills[first]):
                        for j, members in req.items():
                            for i in members:
                                expected_live[valid[i]["uid"], j] = int(paths[i][j-1])
                    actual = [r for r in live if r["dataset"] == ds]
                    assert len(actual) == len(expected_live) == budget + total
                    assert {(r["uid"],int(r["level"])):int(r["chose_word"]) for r in actual} == expected_live
                    for key in ("recall","calls"):
                        same(report[ds]["split"][key],row[key])
                    live_total += len(actual)
            assert len(totals) == len(stats[model, ds]) == 5
            for s in stats[model,ds]:
                variant, a = s["variant"], int(s["a"])
                g = totals[variant, a]
                assert sorted(int(r["trial"]) for r in g) == list(range(256))
                for key in ("recall","calls","per_case","gap","saved","abs_gap","rounds","first",
                            "prefix_under","under","pilot_calls","changed"):
                    same(s[key],statistics.mean(float(r[key]) for r in g))
                same(s["cost_sd"],statistics.stdev(float(r["per_case"]) for r in g))
                same(s["recall_sd"],statistics.stdev(float(r["recall"]) for r in g))
                if variant == "calibrated":
                    same(s["tail"],rank_target(n,k,a,variant)[1])
    assert live_total == len(live)
    print(f"Checked {32*len(fixed)} initial splits, {n_draw} sampled orders and {live_total} live decisions.")


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv)>1 else Path("results"))

"""Replay sampled first splits and compare to every fixed root, on stored bit grids."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from analyze import load_ledgers, write_table
from grid_analysis import ALL, PANELS, path_info, read_grid
from metrics import budget
from opacity import bins, from_scores, select
from paired_data import DATASETS
from split_search import draw_seed, pilot_rank, reference_bins, select_split

SCHEDULE = (("calibrated", 32), ("empirical", 32), ("calibrated", 16),
            ("calibrated", 64), ("calibrated", 128))
REPS = 256


def one(ds, model, pool, tables):
    y, bits = pool["y"], pool["bits"]
    n = len(bits)
    k, failures = budget(n, 20), int(y.sum())
    reversed_n = int((bits[:, :-1] & ~bits[:, 1:]).any(axis=1).sum())
    base, cost, steps = select(n, k, lambda ix, j: bits[ix, j - 1])
    original = bins(bits)
    meta = dict(panel="main" if model in PANELS["main"] else "extra", dataset=ds, model=model)
    fixed = {}
    probabilities = {}
    base_recall = base @ y / failures

    def lookup(ix, j):
        return bits[ix, j - 1]

    for j in range(1, 33):
        p, detail = select_split(n, k, lookup, first=j)
        keys = reference_bins(bits, j)
        np.testing.assert_allclose(p, from_scores(keys, k), atol=1e-12, rtol=0)
        if j == 32:
            assert np.array_equal(original, keys) and detail["calls"] == cost
            assert detail["rounds"] == len(steps)
        changed = int((original != keys).sum())
        swaps = np.abs(base - p).sum() / 2
        recall = p @ y / failures
        assert abs(recall - base_recall) * failures <= swaps + 1e-8
        assert swaps <= changed + 1e-8 and changed <= reversed_n
        fixed[j] = dict(**meta, **detail, n=n, quota=k, failures=failures,
                        reversals=reversed_n, changed=changed, swaps=swaps, recall=recall,
                        gap=recall-base_recall, saving=(cost-detail["calls"])/cost)
        probabilities[j] = p
        tables["fixed"].append(fixed[j])
    for variant, a in SCHEDULE:
        if variant == "calibrated":
            rank, tail = pilot_rank(n, k, a)
        else:
            rank, tail = (a*k+n-1)//n, np.nan
        seed = draw_seed(ALL.index(model), list(DATASETS).index(ds), a)
        rng = np.random.default_rng(seed)
        local = []
        for t in range(REPS):
            ids = rng.choice(n, a, replace=False)
            p, details = select_split(n, k, lookup, ids=ids, rank=rank)
            j = details["first"]
            assert j == min(32, int(np.sort(original[ids])[rank-1]))
            assert np.array_equal(probabilities[j], p)
            chosen = fixed[j]
            prefix_under = int(j < 32 and (original <= j).sum() < k)
            assert chosen["calls"] <= details["calls"] <= chosen["calls"] + details["pilot_calls"]
            local.append(dict(**meta, variant=variant, a=a, trial=t, rank=rank,
                              members=" ".join(map(str, sorted(ids))),
                              prefix_under=prefix_under, **details, recall=chosen["recall"],
                              gap=chosen["gap"], abs_gap=abs(chosen["gap"]), changed=chosen["changed"],
                              saved=(cost-details["calls"])/cost))
        tables["draws"].extend(local)
        df = pd.DataFrame(local)
        results = df[["first", "prefix_under", "under", "pilot_calls", "calls", "rounds",
                      "per_case", "recall", "gap", "abs_gap", "changed", "saved"]].mean().to_dict()
        tables["pilot"].append(dict(**meta, variant=variant, a=a, repeats=REPS, rank=rank,
                                    tail=tail, recall_sd=df.recall.std(), cost_sd=df.per_case.std(),
                                    **results))
    return fixed


def run(root, keys=ALL):
    primary = load_ledgers(root)
    tables = {k: [] for k in ("fixed", "draws", "pilot", "comparisons")}
    for model in keys:
        data = read_grid(root, model, primary)
        print("Replaying", model, flush=True)
        both = {ds: one(ds, model, path_info(rows), tables) for ds, rows in data.items()}
        for ds, fixed in both.items():
            other, = [x for x in both if ds != x]

            def cheapest(d):
                return min(d, key=lambda j: (d[j]["calls"], -j))

            for tag, j in [("quarter", 8), ("half", 16), ("full", 32),
                           ("source", cheapest(both[other])), ("least", cheapest(fixed))]:
                tables["comparisons"].append(dict(rule=tag, **fixed[j]))
    for kind, dat in tables.items():
        write_table(dat, root / ("split_" + kind + ".csv"))
    s = pd.DataFrame(tables["pilot"])
    print(s.groupby(["panel","dataset","variant","a"])[
        ["prefix_under","under","recall","abs_gap","per_case","saved","rounds"]].mean().round(5))
    c = pd.DataFrame(tables["comparisons"])
    print(c.groupby(["panel","dataset","rule"])[
        ["calls","rounds","recall","per_case","saving"]].mean().round(5))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    run(p.parse_args().results)

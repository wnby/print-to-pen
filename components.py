"""Split each fixed-pool comparison into two additive parts. See workflow/components.md."""
import argparse
from pathlib import Path

import numpy as np

from analyze import write_table
from project import write_rows
from score_source import ENCODERS, DECODERS, HISTORY, inputs
from vl_forecast import COLLECTIONS, MODELS
from vl_summary import performance, source

PARTS = ("tier", "score", "total")
SIDES = ("own", "borrowed", "gap")


def tiers(blank, printed):
    """Ordinal codes for (unflagged, blank), preserving every exact tie."""
    assert len(printed) == len(blank) and np.isfinite(blank).all() and np.isfinite(printed).all()
    index = np.unique(blank, return_inverse=True)[1]
    return index + len(blank) * (printed >= 0)


def total_rank(scores, ties):
    """Sum twice-midranks from equal-length lists. Resolve final ties by the old hash."""
    total = np.zeros(len(ties), dtype=np.int64)
    assert len(set(ties)) == len(ties)
    for score in scores:
        _, code, count = np.unique(score, return_inverse=True, return_counts=True)
        assert len(code) == len(total)
        total += (2 * count.cumsum() - count + 1)[code]
    assert total.sum() == len(scores) * len(total) * (len(total)+1)
    order = np.lexsort((np.asarray(ties), total))
    position = np.empty_like(order)
    position[order] = np.arange(1, len(order)+1)
    return total, position


def rankings(scores, meta):
    ranks = {}
    for model in ENCODERS + DECODERS:
        b, p, _ = scores[model].T
        ranks[model] = np.stack((b, tiers(b, p), p), axis=1)
    # The middle column is new. Columns 0 and 2 must recover the advance lists,
    # including their exact tie handling across the six individual models.
    combined = [total_rank([ranks[m][:,j] for m in MODELS], meta.tie) for j in range(3)]
    for j, key in ((0, "b"), (2, "p")):
        assert np.array_equal(combined[j][0], meta[key].to_numpy(int))
        assert np.array_equal(combined[j][1], scores[HISTORY][:, j//2])
    ranks[HISTORY] = np.stack([pair[1] for pair in combined], axis=1)
    return ranks, combined[1]


def cells(scores, ranks, index, weights, full):
    """Compare all 12 x 12 single sources plus the two aggregate transfers in the point run."""
    out = {}
    all_models = ENCODERS + DECODERS
    for t in all_models if full else MODELS + DECODERS:
        eligible = scores[t][:, 0] > 0
        y = scores[t][eligible, 2] < 0
        if full:
            sources = all_models + ((HISTORY,) if t in DECODERS else ())
        else:
            sources = MODELS + ((t, HISTORY) if t in DECODERS else ())
        for s in sources:
            methods = [performance(y, value, index[eligible], weights)
                       for value in ranks[s][eligible].T]
            b, tier, p = methods
            assert all(np.array_equal(b[:, :3], x[:, :3]) for x in (tier, p))
            # One row of [n,k,F,B hits,T hits,P hits, T-B, P-T, P-B].
            a, c, z = [v[:, 4] for v in methods]
            effects = np.column_stack((c-a, z-c, z-a)) * 100
            assert np.allclose(effects[:, 0]+effects[:, 1], effects[:, 2], equal_nan=True)
            out[t,s] = np.column_stack((b[:, :3], *(v[:, 3] for v in methods), effects))
    return out


def panel(out):
    for group in ("initial",) + DECODERS:
        targets = MODELS if group == "initial" else (group,)
        own = np.mean([out[t,t][:, 6:] for t in targets], axis=0)
        types = ("individual",) if group == "initial" else ("aggregate", "individual")
        for mode in types:
            sources = (HISTORY,) if mode == "aggregate" else MODELS
            borrowed = np.mean([out[t,s][:, 6:] for t in targets for s in sources if s != t], axis=0)
            yield group, mode, np.stack([own, borrowed, own - borrowed], axis=1)


def summarize(ds, meta, clusters, scores, ranks, observed, rows, draws, balance):
    for axis in ("word", "object"):
        labels, index = np.unique(meta[axis], return_inverse=True)
        group = clusters[(clusters.dataset == ds) & (clusters.cluster == axis)]
        assert np.array_equal(group.draw, np.arange(4000))
        w = np.array([np.fromstring(x, dtype=np.int32, sep=" ") for x in group.counts])
        assert w.shape == (4000, len(labels)) and w.min() >= 0 and (w.sum(1) == len(labels)).all()
        out = cells(scores, ranks, index, w, False)
        for name, mode, value in panel(out):
            point = observed[name,mode]
            valid = np.isfinite(value).all(axis=(1,2))
            assert valid.any() and np.isfinite(point).all()
            lo, hi = np.quantile(value[valid], [0.025, 0.975], axis=0)
            tag = dict(dataset=ds, cluster=axis, target=name, mode=mode)
            for a, side in enumerate(SIDES):
                for b, part in enumerate(PARTS):
                    rows.append(dict(**tag, side=side, part=part, effect_pp=point[a,b],
                                     low_pp=lo[a,b], high_pp=hi[a,b], valid=valid.sum(),
                                     undefined=(~valid).sum()))
            # Additional retrospective comparison after seeing the components.
            # Use paired differences, since the two transfers share every case.
            change = value[valid, 2, 0] - value[valid, 2, 1]
            ldiff, hdiff = np.quantile(change, [0.025,0.975])
            balance.append(dict(**tag, difference_pp=point[2,0]-point[2,1],
                                low_pp=ldiff, high_pp=hdiff,
                                valid=valid.sum(), undefined=(~valid).sum()))
            for i, v in enumerate(value):
                numbers = {side+"_"+part: format(v[a,b], ".12g") if valid[i] else ""
                           for a, side in enumerate(SIDES) for b, part in enumerate(PARTS)}
                draws.append(dict(**tag, draw=i, **numbers))
        print(ds, axis, "complete", flush=True)


def run(root, dest):
    meta, bank = inputs(root, DECODERS)
    clusters = source(root, "cluster_counts.csv.gz")
    records, cases, rows, draws, balance = [], [], [], [], []
    for ds, n in COLLECTIONS.items():
        take = meta.dataset.eq(ds).to_numpy()
        scores = {m: v[take] for m,v in bank.items()}
        frame = meta[take]
        ranks, (rank_sum, order) = rankings(scores, frame)
        records.extend(dict(dataset=ds, uid=u, twice_sum=r, position=p)
                       for u,r,p in zip(frame.uid, rank_sum, order))
        out = cells(scores, ranks, np.zeros(n, int), np.ones((1,1), int), True)
        for (t,s), cell in out.items():
            u,k,f,b,c,p,d1,d2,d3 = cell[0]
            cases.append(dict(dataset=ds, target=t, source=s, n=int(u), k=int(k), failures=int(f),
                              blank_hits=b, tier_hits=c, print_hits=p,
                              tier_pp=d1, score_pp=d2, total_pp=d3))
        observed = {(t,s): v[0] for t,s,v in panel(out)}
        summarize(ds, frame, clusters, scores, ranks, observed, rows, draws, balance)
    assert (len(records), len(cases), len(rows), len(draws)) == (2162, 292, 180, 80000)
    dest.mkdir(exist_ok=True, parents=True)
    write_table(records, dest/"component_ranks.csv")
    write_table(cases, dest/"component_cells.csv")
    write_table(rows, dest/"component_intervals.csv")
    write_table(balance, dest/"component_balance.csv")
    write_rows(draws, dest/"component_draws.csv.gz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path)
    options = parser.parse_args()
    run(options.results, options.out or options.results)

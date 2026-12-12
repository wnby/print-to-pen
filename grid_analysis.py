"""Decision-only audit. All analysis here runs on the public CSV files."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import load_ledgers, write_table
from bootstrap import weighted_performance, SEED
from metrics import budget, evaluate, ranking_curve
from opacity import bins, crossing, from_scores, path_diagnostics, select
from paired_data import DATASETS, MODELS

PANELS = {"main": MODELS, "extra": ("rn50", "dc32", "meta16")}
ALL = PANELS["main"] + PANELS["extra"]
LEVELS = [f"g{j:02d}" for j in range(1, 32)] + ["p"]
PCTS = (5, 10, 20, 40, 60, 80)
DEPTHS = range(6)


def read_grid(path, key, primary):
    data = pd.read_csv(path / f"grid_{key}.csv.gz", float_precision="round_trip", keep_default_na=False)
    assert len(data) == sum(DATASETS.values()) and data.model.eq(key).all()
    out = {}
    for ds, n in DATASETS.items():
        rows = data[data.dataset.eq(ds)].sort_values("uid").reset_index(drop=True)
        ref = primary[ds].get(key, primary[ds][MODELS[0]])
        assert len(rows) == n and rows.uid.nunique() == n
        assert all(rows[c].equals(ref[c]) for c in ("uid", "object", "word"))
        assert np.isfinite(rows[["b", "h"] + LEVELS].to_numpy()).all()
        assert not (rows[["b", "h", "p"]].to_numpy() == 0).any()
        if key in MODELS:
            for v, alt in zip(["b", "h", "p", "g08", "g16", "g24"],
                              ["b", "h", "p", "x25", "x50", "x75"]):
                np.testing.assert_allclose(rows[v], ref[alt], rtol=0, atol=1e-12)
        out[ds] = rows
    return out


def single(bits, y):
    """All one-query controls, with expected hits under uniform ties."""
    scores = {}
    for j, b in enumerate(bits.T, 1):
        hits, _, _ = ranking_curve(y, -b.astype(int))
        scores[j] = {pct: hits[budget(len(y), pct)] / y.sum() for pct in PCTS}
    return {pct: max(scores, key=lambda j: (round(scores[j][pct], 13), j)) for pct in PCTS}


def path_info(frame):
    keep = frame.b.to_numpy() > 0
    sub = frame[keep]
    y = sub.h.to_numpy() < 0
    bits = sub[LEVELS].to_numpy() < 0
    return dict(y=y, eligible=keep, bits=bits, best=single(bits, y), data=sub)


def scores_at(target, source, pct=20):
    bits = target["bits"]
    d = target["data"]
    return dict(full=-bits[:, -1].astype(int), quarter=-bits[:, 7].astype(int),
                half=-bits[:, 15].astype(int), four=-bits[:, [7, 15, 23, 31]].sum(1),
                source=-bits[:, source["best"][pct] - 1].astype(int),
                oracle=-bits[:, target["best"][pct] - 1].astype(int),
                search=bins(bits), first=crossing(bits), count=-bits.sum(1),
                blank=d.b.to_numpy(), print=d.p.to_numpy())


def summarize_key(ds, key, current, source, tables):
    panel = "main" if key in MODELS else "extra"
    meta = dict(panel=panel, dataset=ds, model=key)
    bits, y = current["bits"], current["y"]
    n = len(y)
    tables["paths"].append(dict(**meta, n=n, failures=y.sum(), full_yes=bits[:, -1].sum(),
        ties=int((current["data"][LEVELS].to_numpy() == 0).sum()), **path_diagnostics(bits)))
    keys = {depth: bins(bits, depth) for depth in DEPTHS}
    for j in range(1, 33):
        z = -bits[:, j - 1].astype(int)
        tables["single"].append(dict(**meta, j=j, fraction=j/32, positive=int((-z).sum()),
                                     **evaluate(y, z)))
    for pct in PCTS:
        k = budget(n, pct)
        for depth in DEPTHS:
            prob, calls, trace = select(n, k, lambda ids, j: bits[ids, j-1], depth)
            np.testing.assert_allclose(prob, from_scores(keys[depth], k), atol=1e-12)
            expected = evaluate(y, keys[depth], pct)
            assert abs(expected["hits"] - prob @ y) < 1e-7
            unresolved = np.sum((prob > 0) & (prob < 1))
            tables["depth"].append(dict(**meta, pct=pct, depth=depth, calls=calls,
                per_case=calls/n, unresolved=unresolved, **expected))
            if pct == 20 and depth == 5:
                for step, (level, size, pos, quota) in enumerate(trace):
                    tables["trace"].append(dict(**meta, step=step, j=level,
                        asked=size, positives=pos, slots=quota))
        for method, values in scores_at(current, source, pct).items():
            j = source["best"][pct] if method == "source" else (
                current["best"][pct] if method == "oracle" else {"full": 32, "quarter": 8, "half": 16}.get(method, 0))
            tables["ranking"].append(dict(**meta, pct=pct, method=method, j=j,
                                          **evaluate(y, values, pct)))


def grouped_ci(items, all_data, panel, ds, rows):
    """Resample common groups across checkpoints. Source choices stay fixed."""
    opposite, = [key for key in DATASETS if key != ds]
    methods = ["search", "full", "quarter", "four", "source", "print", "blank", "first"]
    for group_id, cluster in enumerate(("word", "object")):
        base = all_data[PANELS[panel][0]][ds]
        labels, ids = np.unique(base[cluster], return_inverse=True)
        size = len(labels)
        rng = np.random.default_rng(SEED + 100 * list(DATASETS).index(ds) + group_id)
        draws = rng.multinomial(size, np.ones(size)/size, size=4000).astype(np.int32)
        draws = np.vstack([np.ones((1, size), dtype=np.int32), draws])
        blocks = {}
        for model in PANELS[panel]:
            current = items[model][ds]
            source = items[model][opposite]
            values = scores_at(current, source)
            blocks[model] = {m: weighted_performance(current["y"], values[m],
                ids[current["eligible"]], draws) for m in methods}
        agg = {m: np.mean([d[m] for d in blocks.values()], axis=0) for m in methods}
        for key, table in dict(**blocks, macro=agg).items():
            quantities = dict(table)
            for m in methods[1:]:
                quantities["search-" + m] = table["search"] - table[m]
            quantities["print-blank"] = table["print"] - table["blank"]
            quantities["print-full"] = table["print"] - table["full"]
            for name, stat in quantities.items():
                low, high = np.quantile(stat[1:], [.025, .975], axis=0)
                for i, metric in enumerate(["recall", "auroc"]):
                    rows.append(dict(panel=panel, dataset=ds, model=key, cluster=cluster, draws=4000,
                        metric=metric, comparison=name, estimate=stat[0, i], low=low[i], high=high[i]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    primary = load_ledgers(args.results)
    data = {k: read_grid(args.results, k, primary) for k in ALL}
    items = {k: {ds: path_info(f) for ds, f in by_ds.items()} for k, by_ds in data.items()}
    tables = {k: [] for k in ("paths", "trace", "depth", "ranking", "single", "intervals")}
    for key, d in items.items():
        for ds, current in d.items():
            other, = [name for name in d if name != ds]
            summarize_key(ds, key, current, d[other], tables)
    for panel in PANELS:
        for ds in DATASETS:
            grouped_ci(items, data, panel, ds, tables["intervals"])
    for name, rows in tables.items():
        write_table(rows, args.results / ("grid_" + name + ".csv"))
    rank = pd.DataFrame(tables["ranking"])
    print(rank[rank.pct.eq(20)].groupby(["panel", "dataset", "method"]).recall.mean().unstack().round(4))
    depth = pd.DataFrame(tables["depth"])
    print(depth[depth.pct.eq(20)].groupby(["panel", "dataset", "depth"])[["recall", "per_case"]].mean())


if __name__ == "__main__":
    main()

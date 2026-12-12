"""Paired, collection-level cluster resampling; same draw for all checkpoints."""
import argparse
from pathlib import Path

import numpy as np

from analyze import PROXIES, load_ledgers, write_table
from metrics import all_scores, evaluate
from paired_data import DATASETS
from project import write_rows

METHODS = ("blank", "print", "midpoint", "shift", "generic", "x50", "flag", "tree",
           "vote", "two", "flag50", "flag_blank")
CONTRASTS = (("print", "blank"), ("midpoint", "print"), ("print", "shift"),
             ("print", "generic"), ("x50", "midpoint"), ("x50", "print"),
             ("flag", "blank"), ("print", "flag"), ("print", "flag_blank"),
             ("tree", "flag"), ("tree", "print"), ("tree", "two"), ("tree", "vote"),
             ("tree", "flag50"), ("tree", "blank"), ("vote", "flag"))
SEED = 20261212


def weighted_performance(y, s, cluster, draws, batch=200):
    """Compute tie-averaged recall@20 and AUROC under integer cluster weights.

    Repeating identical rows does not change their order. Sort once, then
    re-form every resample's tied blocks and cut at that draw's exact K.
    """
    perm = np.argsort(s, kind="stable")
    y, s, cluster = y[perm].astype(np.int32), s[perm], cluster[perm]
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    out = np.empty((len(draws), 2), dtype=float)
    for index in range(0, len(draws), batch):
        v = draws[index:index+batch, cluster]
        frequency = np.add.reduceat(v, starts, axis=1, dtype=np.int32)
        positives = np.add.reduceat(v * y[None], starts, axis=1, dtype=np.int32)
        negatives = frequency - positives
        cumul = frequency.cumsum(1, dtype=np.int32)
        hits = positives.cumsum(1, dtype=np.int32)
        n, f = cumul[:, -1], hits[:, -1]
        assert np.all((f > 0) & (f < n))
        k = (n + 4) // 5
        row = np.arange(len(v))
        j = (cumul >= k[:, None]).argmax(axis=1)
        gap = (cumul[row, j] - k) / frequency[row, j]
        captures = hits[row, j] - gap * positives[row, j]
        auc = ((hits - positives * .5) * negatives).sum(1) / (f * (n - f))
        out[index:index+len(v), 0] = captures / f
        out[index:index+len(v), 1] = auc
    return out


def resample(path, draws=4000):
    data = load_ledgers(path)
    history=[]
    effects=[]
    records = []
    for j, (ds, checkpoints) in enumerate(data.items()):
        other, = [name for name in DATASETS if name != ds]
        base = next(iter(checkpoints.values()))
        for a, group in enumerate(("word", "object")):
            rng = np.random.default_rng(SEED + 100*j + a)
            classes, ids = np.unique(base[group], return_inverse=True)
            count = len(classes)
            weights = rng.multinomial(count, np.ones(count)/count, size=draws).astype(np.int32)
            history.extend(dict(dataset=ds,cluster=group,draw=i,seed=SEED+100*j+a,
                               counts=" ".join(map(str,w.tolist()))) for i,w in enumerate(weights))
            weights = np.vstack([np.ones((1, count), dtype=np.int32), weights])
            blocks = {}
            for model, frame in checkpoints.items():
                valid = frame.b.to_numpy() > 0
                sample = frame[valid]
                y = (sample.h.to_numpy() < 0)
                ref = data[other][model]
                scores, _ = all_scores(sample[PROXIES], ref[ref.b > 0])
                results = {}
                for key in METHODS:
                    stats = weighted_performance(y, scores[key], ids[valid], weights)
                    raw = evaluate(y, scores[key])
                    np.testing.assert_allclose(stats[0], [raw["recall"], raw["auroc"]], atol=1e-11)
                    results[key] = stats
                blocks[model] = results
            avg = {key: np.mean([r[key] for r in blocks.values()], axis=0) for key in METHODS}
            for i in range(draws):
                values={key+"_"+metric:format(stats[i+1,h],".12g")
                        for key,stats in avg.items() for h,metric in enumerate(("recall","auroc"))}
                effects.append(dict(dataset=ds,cluster=group,draw=i,**values))
            for model, vals in dict(**blocks, macro=avg).items():
                quantities = dict(vals)
                for first, second in CONTRASTS:
                    quantities[first + "-" + second] = vals[first] - vals[second]
                for name, stat in quantities.items():
                    low, high = np.quantile(stat[1:], [.025, .975], axis=0)
                    for i, metric in enumerate(("recall", "auroc")):
                        records.append(dict(dataset=ds, model=model, cluster=group, n_clusters=count,
                            draws=draws, metric=metric, comparison=name,
                            estimate=stat[0, i], low=low[i], high=high[i]))
            print("Complete", ds, group, draws, flush=True)
    write_table(records, path / "intervals.csv")
    write_rows(history,path/"cluster_counts.csv.gz")
    write_rows(effects,path/"cluster_metrics.csv.gz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    resample(args.results)

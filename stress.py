"""Exploratory checks for crossed label dependence and individual influential groups."""
from pathlib import Path
import argparse
import numpy as np
from analyze import load_ledgers, write_table
from bootstrap import weighted_performance
from project import write_rows


def sampling(base, seed, history=None):
    rng = np.random.default_rng(seed)
    n = len(base)
    draws = np.ones((4000, n), dtype=np.int32)
    for group in ("word", "object"):
        levels, ids = np.unique(base[group], return_inverse=True)
        g = len(levels)
        weights = rng.multinomial(g, np.full(g, 1 / g), size=len(draws)).astype(np.int32)
        if history is not None:
            history.extend(dict(dataset=base.dataset.iloc[0],cluster=group,draw=i,seed=seed,
                                counts=" ".join(map(str,w.tolist()))) for i,w in enumerate(weights))
        draws *= weights[:, ids]
        yield ("delete_" + group, (np.arange(g)[:, None] != ids[None, :]).astype(np.int32))
    yield ("crossed", draws)


def run(path):
    records = []
    history=[]
    for j, (ds, panel) in enumerate(load_ledgers(path).items()):
        base = next(iter(panel.values()))
        n = len(base)
        for name, weights in sampling(base, 3109+j, history):
            ids = np.arange(n)
            vals = []
            for frame in panel.values():
                choose = frame.b.to_numpy() > 0
                slim = frame[choose]
                y = slim.h.to_numpy() < 0
                result = [weighted_performance(y, slim[v].to_numpy(), ids[choose], weights)
                          for v in ("b", "p")]
                vals.append(result[1]-result[0])
            effects = np.mean(vals, axis=0)
            for h, metric in enumerate(("recall", "auroc")):
                x = effects[:, h]
                records.append(dict(dataset=ds, check=name, metric=metric, repetitions=len(x),
                     minimum=x.min(), low=np.quantile(x, .025), median=np.median(x),
                     high=np.quantile(x, .975), maximum=x.max()))
    write_table(records, path / "stress.csv")
    write_rows(history,path/"crossed_counts.csv.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    run(p.parse_args().results)

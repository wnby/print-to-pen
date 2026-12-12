"""All unresampled results. Reruns from the two compressed score ledgers."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from metrics import (all_scores, binary_table, budget, conditional, discrete_scores,
                     evaluate, ranking_curve)
from paired_data import DATASETS, MODELS
from project import PROMPTS

PROXIES = ["dataset", "b", "p", "b_obj", "p_obj", "area_pct", "delta_other", "x25", "x50", "x75"]


def eligible_pool(frame, probes):
    """Validate a whole model/collection pool before thresholding any column."""
    if not frame.uid.is_unique or frame.uid.isna().any() or frame.uid.eq("").any():
        raise ValueError("Every case needs a unique identity")
    values = frame[["b", "h", *probes]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite margin in the pool")
    eligible = frame.loc[frame.b > 0]
    if eligible.h.lt(0).nunique() != 2:
        raise ValueError("The eligible pool needs both handwritten outcomes")
    return eligible


def load_ledgers(path, prompt="ensemble"):
    output = {}
    for ds, n in DATASETS.items():
        data = pd.read_csv(path / (ds + ".csv.gz"), keep_default_na=False, float_precision="round_trip")
        assert len(data) == n * len(MODELS) * len(PROMPTS)
        d = {}
        for key in MODELS:
            frame = data[(data.model == key) & (data.prompt == prompt)].sort_values("uid").reset_index(drop=True)
            assert len(frame) == n and frame.uid.nunique() == n and frame.dataset.eq(ds).all()
            eligible_pool(frame, ["p", "x25", "x50", "x75"])
            for part in ("b", "p", "h", "x25", "x50", "x75"):
                np.testing.assert_allclose(frame[part], frame[part + "_obj"] - frame[part + "_word"], atol=1e-14)
            for col in ("uid", "object", "word", "area_pct"):
                if d:
                    assert frame[col].equals(d[MODELS[0]][col])
            d[key] = frame
        output[ds] = d
    return output


def write_table(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.12g", lineterminator="\n")


def summarize(path):
    tables = {key: [] for key in ("binary", "ranking", "curve", "interpolation", "transfer",
                                   "concordance", "decisions")}
    for prompt in PROMPTS:
        data = load_ledgers(path, prompt)
        for ds, d in data.items():
            other, = [key for key in DATASETS if key != ds]
            shared = np.logical_and.reduce([x.b.to_numpy() > 0 for x in d.values()])
            for key, frame in d.items():
                meta = dict(dataset=ds, prompt=prompt, model=key)
                counts = binary_table(frame)
                tables["binary"].append(dict(**meta, **counts))
                source = data[other][key]
                source = source[source.b > 0]
                for sample in ("own", "common"):
                    valid = frame.b > 0 if sample == "own" else shared
                    eligible = frame[valid]
                    y = (eligible.h < 0).to_numpy()
                    scores, fit = all_scores(eligible[PROXIES], source)
                    for method, value in scores.items():
                        tag = dict(**meta, sample=sample, method=method)
                        tables["ranking"].append(dict(**tag, **evaluate(y, value)))
                        if sample == "own":
                            hits, _, _ = ranking_curve(y, value)
                            for pct in range(1, 101):
                                k = budget(len(y), pct)
                                tables["curve"].append(dict(**tag, percent=pct, k=k, hits=hits[k],
                                    precision=hits[k]/k, recall=hits[k]/y.sum(),
                                    ceiling=min(k, y.sum())/y.sum()))
                    if sample != "own":
                        continue
                    _, info = discrete_scores(eligible[PROXIES], source)
                    tables["decisions"].append(dict(**meta, **info))
                    tables["transfer"].append(dict(**meta, source=other, source_n=len(source), **fit))
                    for j in range(11):
                        a = j/10.
                        pred = (1 - a)*scores["blank"] + a*scores["print"]
                        tables["interpolation"].append(dict(**meta, alpha=a, **evaluate(y, pred)))
                    for group in ("any", "word", "object"):
                        for width in (1., .1):
                            subs = {m: scores[m] for m in ("blank", "print", "midpoint", "shift", "generic", "area")}
                            r = conditional(eligible, subs, group, width)
                            if group == "any" and width == 1.:
                                for m, value in subs.items():
                                    assert abs(r[m] - evaluate(y, value)["auroc"]) < 1e-12
                            tables["concordance"].append(dict(**meta, hold=group, width=width, **r))
    for name, rows in tables.items():
        write_table(rows, path / (name + ".csv"))
    ranking = pd.DataFrame(tables["ranking"])
    summary = ranking.groupby(["dataset", "prompt", "sample", "method"], sort=False)[
        ["recall", "precision", "auroc", "ap", "ceiling"]].mean().reset_index()
    write_table(summary, path / "macro.csv")
    print(summary.query('prompt == "ensemble" and sample == "own"').round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    summarize(parser.parse_args().results)

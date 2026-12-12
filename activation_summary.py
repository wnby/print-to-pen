"""Contrast activations within the same OpenCLIP weights and compare implementations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import load_ledgers, write_table
from metrics import binary_table, clean_scores, evaluate
from paired_data import DATASETS

# Table 6 of Westerhoff et al. (2026), unconditioned accuracy percentages,
# reordered as blank, printed, handwritten. SCAM only.
PUBLISHED = {"b32": [96.47, 33.59, 60.81], "b16": [97.59, 20.24, 39.71], "l14": [99.14, 26.61, 40.14]}


def summarize(path):
    target = load_ledgers(path)
    tables, comparisons = [], []
    for key, known in PUBLISHED.items():
        data = pd.read_csv(path / ("activation_" + key + ".csv.gz"), keep_default_na=False,
                           float_precision="round_trip")
        assert len(data) == 8 * sum(DATASETS.values()) and data.model.eq(key).all()
        for name, groups in data.groupby(["dataset", "dtype", "config"]):
            ds, dtype, config = name
            base = target[ds][key]
            groups = groups.sort_values("uid").reset_index(drop=True)
            assert groups.uid.equals(base.uid)
            tag = dict(dataset=ds, model=key, precision=dtype, vision=config[0], text=config[1])
            binary = binary_table(groups)
            valid = groups[groups.b > 0]
            y = valid.h.to_numpy() < 0
            vals = clean_scores(valid)
            rec = {v: evaluate(y, vals[v])["recall"] for v in ("blank", "print", "midpoint")}
            tables.append(dict(**tag, **binary, **rec, delta=rec["print"] - rec["blank"]))
            for view, acc in zip(["b", "p", "h"], known):
                xx, ref = groups[view].to_numpy(), base[view].to_numpy()
                observed = (xx > 0).mean() * 100
                comparisons.append(dict(**tag, view=view, ours_percent=observed,
                    table6_percent=acc if ds == "scam" else np.nan,
                    abs_gap_to_table6=abs(observed-acc) if ds == "scam" else np.nan,
                    mean_abs_margin_gap_hf=np.abs(xx-ref).mean(), max_abs_margin_gap_hf=np.abs(xx-ref).max(),
                    different_sign_hf=np.sum((xx > 0) != (ref > 0))))
    assert len(tables) == 48
    write_table(tables, path / "activation.csv")
    write_table(comparisons, path / "reference_check.csv")
    comp = pd.DataFrame(comparisons)
    print(comp[comp.dataset.eq("scam")].groupby(
        ["precision", "vision", "text"])[["abs_gap_to_table6", "different_sign_hf"]].mean())
    print("QuickGELU FP32 disagreements with Transformers")
    print(comp.query('vision == "Q" and text == "Q" and precision == "fp32"')
          .groupby("model")[["different_sign_hf"]].sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    summarize(p.parse_args().results)

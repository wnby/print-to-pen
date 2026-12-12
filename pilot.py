"""Pilot-only opacity selection and a finite-pool check of its recall bound."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import load_ledgers, write_table
from grid_analysis import ALL, PANELS, PCTS, LEVELS, read_grid
from opacity import bins, from_scores
from metrics import budget

REPEATS = 256
SIZES = (16, 64, 128)
from project import write_rows

SEED = 462080


def probe(n, ids, query, pct=20):
    """Use 6 decisions per pilot item, then 1 per remaining item. No scores."""
    ids = np.asarray(ids, dtype=int)
    m = len(ids)
    if not 0 < pct < 100 or not 0 < m <= n or len(np.unique(ids)) != m or (ids < 0).any() or (ids >= n).any():
        raise ValueError("Invalid pilot or budget")
    lo, hi = 0, 32
    observed = {}
    for step in range(6):
        j = 32 if step == 0 else (lo + hi) // 2
        flags = np.asarray(query(ids, j), dtype=bool)
        assert flags.shape == (m,) and j not in observed
        observed[j] = flags
        if step:
            if 100 * int(flags.sum()) >= m * pct:
                hi = j
            else:
                lo = j
    chosen = min(observed, key=lambda j: (abs(100 * int(observed[j].sum()) - pct * m), -j))
    other = np.ones(n, dtype=bool)
    other[ids] = False
    out = np.empty(n, dtype=bool)
    out[ids] = observed[chosen]
    if other.any():
        out[other] = query(np.flatnonzero(other), chosen)
    return chosen, out, n + 5 * m


def check_levels(y, bits, pct):
    """Check every strength against an ordered-bins reference with uniform ties."""
    n, f = len(y), y.sum()
    k = budget(n, pct)
    keys = bins(bits)
    search = from_scores(keys, k)
    for j in range(1, 33):
        flags = bits[:, j - 1]
        prefix = keys <= j
        m = flags.sum()
        errors = (flags != prefix).sum()
        single = from_scores(~flags, k)
        # Both selectors have mass k. Their total variation bounds every
        # possible difference in positive counts over subsets of these cases.
        distance = .5 * np.abs(search - single).sum()
        gap = (search - single) @ y
        bound = abs(m-k) + errors
        assert abs(gap) <= distance + 1e-8 and distance <= bound + 1e-8
        yield dict(j=j, pct=pct, n=n, failures=f, k=k, positives=m, exceptions=errors,
                   search_recall=(search @ y)/f, recall=(single @ y)/f,
                   signed_gap=gap/f, variation=distance, bound=min(1.0, bound/f))


def run(root):
    primary = load_ledgers(root)
    bounds, pilot, draws, transcripts = [], [], [], []
    for i, key in enumerate(ALL):
        for d, (ds, df) in enumerate(read_grid(root, key, primary).items()):
            meta = dict(dataset=ds, model=key, panel="main" if key in PANELS["main"] else "extra")
            frame = df[df.b > 0]
            n = len(frame)
            bits = frame[LEVELS].to_numpy() < 0
            y = frame.h.to_numpy() < 0
            ref = {}
            for pct in PCTS:
                for row in check_levels(y, bits, pct):
                    bounds.append(dict(**meta, **row))
                    if pct == 20:
                        ref[row["j"]] = row
            for m in SIZES:
                rng = np.random.default_rng(SEED + 1000*i + 200*d + m)
                local = []
                for it in range(REPEATS):
                    ids = rng.choice(n, m, replace=False)
                    sampled = []
                    def ask(indices, level):
                        answered = bits[indices, level-1]
                        if np.array_equal(indices,ids):
                            sampled.append((level,int(answered.sum())))
                        return answered
                    j, flags, calls = probe(n, ids, ask)
                    assert len(sampled)==6
                    transcripts.append(dict(**meta,pilot=m,trial=it,
                        seed=SEED+1000*i+200*d+m,members=" ".join(map(str,ids)),
                        levels=" ".join(str(v) for v,_ in sampled),wins=" ".join(str(z) for _,z in sampled),
                        chosen=j))
                    assert np.array_equal(flags, bits[:, j - 1])
                    row = ref[j]
                    local.append(dict(**meta, pilot=m, trial=it, j=j, calls=calls,
                                      per_case=calls/n, **{k: row[k] for k in
                                      ("recall", "signed_gap", "positives", "exceptions", "bound")}))
                draws.extend(local)
                pool = pd.DataFrame(local)
                pilot.append(dict(**meta, pilot=m, repeats=REPEATS, calls=calls,
                                  per_case=calls/n, recall=pool.recall.mean(),
                                  sd=pool.recall.std(ddof=1), gap=pool.signed_gap.mean(),
                                  mean_abs_gap=pool.signed_gap.abs().mean(),
                                  mean_bound=pool.bound.mean(), mean_j=pool.j.mean()))
    write_rows(transcripts,root/"pilot_trace.csv.gz")
    for name, rows in [("bound", bounds), ("pilot", pilot), ("pilot_draws", draws)]:
        write_table(rows, root / (name + ".csv"))
    print(pd.DataFrame(pilot).groupby(["panel","dataset","pilot"])[
        ["per_case","recall","sd","gap","mean_abs_gap","mean_bound"]].mean().round(5).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    run(p.parse_args().results)

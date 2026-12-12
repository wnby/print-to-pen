"""Sharp limits on the rankings compatible with a fixed binary print test.

These hindsight limits use the withheld failure counts. No upper or lower
bound in this module is implemented as a screening policy.
"""
import argparse
from pathlib import Path
import numpy as np

from analyze import eligible_pool, load_ledgers, write_table
from metrics import ranking_curve, budget


def limits(n, f, m, j, k):
    """Smallest, mean under uniform ties, and largest possible hits in k slots."""
    assert max(0, f + m - n) <= j <= min(m, f)
    first = np.minimum(k, m)
    lo = np.maximum(0, first - m + j) + np.maximum(0, k - first - (n-m) + f-j)
    hi = np.minimum(first, j) + np.minimum(k-first, f-j)
    avg = (first * j / m if m else 0.) + ((k-first)*(f-j)/(n-m) if m < n else 0.)
    return lo, avg, hi


def review_set(scores, k):
    """Refuse set accounting at an ambiguous cutoff, including numerical ties."""
    order = np.argsort(scores, kind="stable")
    if 0 < k < len(scores) and scores[order[k-1]] == scores[order[k]]:
        raise ValueError("A cutoff tie requires probability accounting")
    mask = np.zeros(len(scores), dtype=bool)
    mask[order[:k]] = True
    return mask


def analyze_pool(frame):
    frame = eligible_pool(frame, ["p"])
    p, b = frame.p.to_numpy(), frame.b.to_numpy()
    flags, y = p < 0, frame.h.to_numpy() < 0
    n, f, m, j = len(y), int(y.sum()), int(flags.sum()), int((flags & y).sum())
    k = budget(n, 20)
    t = np.arange(n+1)
    lo, avg, hi = limits(n, f, m, j, t)
    cap = np.minimum(t, f)
    serial = b + (~flags) * 5.
    tier, tier_auc, _ = ranking_curve(y, serial)
    printed, print_auc, _ = ranking_curve(y, p)
    for counts in (avg, tier, printed):
        assert np.all(lo-1e-9 <= counts) and np.all(counts <= hi+1e-9)
    assert np.all(hi <= cap)
    forced = (m-j) * (f-j)
    assert int((cap-hi).sum()) == forced
    best_auc = 1. - forced / (f*(n-f))
    for counts, auc in ((tier, tier_auc), (printed, print_auc)):
        assert abs((cap-counts).sum() - (1.-auc)*f*(n-f)) < 1e-7
    x = review_set(serial, k)
    z = review_set(p, k)
    assert np.count_nonzero(x & flags) == np.count_nonzero(z & flags) == min(k, m)
    inside = z & ~x
    outside = x & ~z
    assert inside.sum() == outside.sum()
    gained = int((inside & y).sum())
    lost = int((outside & y).sum())
    assert gained - lost == printed[k] - tier[k]
    summary = dict(n=n, failures=f, printed=m, both=j, k=k, min_hits=lo[k], max_hits=hi[k],
                   cap_hits=cap[k], tier_hits=tier[k], print_hits=printed[k], slots_changed=inside.sum(),
                   found=gained, lost=lost, gap_flags_pp=100*(cap[k]-hi[k])/f,
                   gap_order_pp=100*(hi[k]-printed[k])/f, forced_inversions=forced,
                   max_auc=best_auc, print_auc=print_auc, tier_auc=tier_auc)
    curve = []
    for pct in range(101):
        idx = budget(n, pct)
        curve.append(dict(percent=pct, k=idx, lower=lo[idx]/f, flag=avg[idx]/f,
                          tier=tier[idx]/f, print=printed[idx]/f, upper=hi[idx]/f, ceiling=cap[idx]/f))
    return summary, curve


def run(root):
    summaries, curves = [], []
    for ds, panel in load_ledgers(root, prompt="ensemble").items():
        for model, frame in panel.items():
            s, c = analyze_pool(frame)
            summaries.append(dict(dataset=ds, model=model, **s))
            curves.extend(dict(dataset=ds, model=model, **r) for r in c)
    write_table(summaries, root / "ordering.csv")
    write_table(curves, root / "ordering_curve.csv")
    print("Flag-order limits and case changes for", len(summaries), "eligible pools.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=Path("results"))
    run(ap.parse_args().results)

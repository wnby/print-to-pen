"""Decision-only search for fixed review budgets.

The search procedure accepts a callback. It cannot access outcome labels or
unqueried decisions. A second implementation sorts all discretized boundaries
to check every replay independently, even on nonmonotone paths.
"""
import numpy as np


def select(n, k, query, depth=5):
    """Return case inclusion probabilities (uniform last tie), calls and trace.

    query(ids, j) returns a 1-D array of booleans for whether the printed
    word wins for case ids at opacity j/32. Blank eligibility is given.
    """
    if not 0 <= depth <= 5 or not 0 < k <= n:
        raise ValueError("Bad resolution or quota")
    active = np.arange(n)
    inclusion = np.zeros(n)
    trace = []
    remaining = k
    lo, hi = 0, 32
    for step in range(depth + 1):
        j = 32 if step == 0 else (lo + hi) // 2
        wins = np.asarray(query(active, j), dtype=bool)
        assert wins.shape == active.shape
        yes = active[wins]
        no = active[~wins]
        trace.append((j, len(active), len(yes), remaining))
        if len(yes) == remaining:
            inclusion[yes] = 1
            remaining = 0
            break
        if len(yes) > remaining:
            active, hi = yes, j
        else:
            inclusion[yes] = 1
            active, lo = no, j
            remaining -= len(yes)
            if step == 0:  # full-strength negatives form the terminal block
                break
    if remaining:
        inclusion[active] = remaining / len(active)
    assert np.isclose(inclusion.sum(), k) and np.all((0 <= inclusion) & (inclusion <= 1))
    return inclusion, sum(t[1] for t in trace), trace


def bins(bits, depth=5):
    """Reference priority key. Small values first, 33 means no full flip."""
    if not 0 <= depth <= 5 or bits.shape[1] != 32:
        raise ValueError("Expected a 32-column grid and depth between 0 and 5")
    n = len(bits)
    pos = np.flatnonzero(bits[:, -1])
    low, high = np.zeros(len(pos), dtype=int), np.full(len(pos), 32, dtype=int)
    for _ in range(depth):
        j = (low + high) // 2
        win = bits[pos, j - 1]
        high = np.where(win, j, high)
        low = np.where(win, low, j)
    rank = np.full(n, 33)
    rank[pos] = high
    return rank


def from_scores(values, k):
    """Inclusion probabilities under increasing score with uniform ties."""
    cut = np.partition(values, k - 1)[k - 1]
    prior = (values < cut).astype(float)
    tie = values == cut
    prior[tie] = (k - prior.sum()) / tie.sum()
    return prior


def crossing(bits):
    """Post-hoc diagnostic requiring all 32 observations."""
    return np.where(bits.any(axis=1), bits.argmax(axis=1) + 1, 33)


def path_diagnostics(bits):
    """Probability of a 1-to-0 reversal and search-vs-first-crossing mismatch."""
    first = crossing(bits)
    rev = (bits[:, :-1] & ~bits[:, 1:]).any(axis=1)
    mismatch = bins(bits) != first
    assert not np.any(mismatch & ~rev)
    return dict(reversed=int(rev.sum()), wrong_bin=int(mismatch.sum()),
                reverse_rate=rev.mean(), wrong_bin_rate=mismatch.mean(),
                max_queries_fixed=1 + 5 * bits[:, -1].mean())

"""Choose a starting opacity by sampling, then refine the boundary group.

The public function needs only N, a review quota, case indices and a binary
callback. Repeated requests to the same (image, opacity) pair are cached.
"""
from functools import lru_cache
from math import comb
import numpy as np


@lru_cache(maxsize=None)
def pilot_rank(n, k, a):
    """Smallest rank with exact hypergeometric upper tail <= 1/10.

    There are k-1 marked items and a draws without replacement. A return
    value a+1 means that even the maximum is insufficient. Use the full
    opacity directly in that case.
    """
    if not (1 <= k <= n and 1 <= a <= n):
        raise ValueError("Invalid population, review quota or sample size")
    total = comb(n, a)
    tail = total
    for x in range(a + 1):
        tail -= comb(k - 1, x) * comb(n + 1 - k, a - x)
        if 10 * tail <= total:
            return x + 1, tail / total
    raise AssertionError("Exhausted support")


def draw_seed(model_index, dataset_index, a):
    return 731987 + model_index * 10000 + dataset_index * 1000 + a


def sample_bin(ids, rank, ask):
    """Read the r-th order statistic of the full-first pilot bins."""
    if rank > len(ids):
        return 33
    lo, hi = 0, 32
    active = ids[ask(ids, 32)]
    if len(active) < rank:
        return 33
    while hi - lo > 1:
        j = (lo + hi) // 2
        wins = ask(active, j)
        npos = int(wins.sum())
        if npos >= rank:
            active, hi = active[wins], j
        else:
            rank -= npos
            active, lo = active[~wins], j
    return hi


def select_split(n, k, query, *, first=None, ids=None, rank=None):
    """Return inclusion probabilities and a log of physical query counts.

    Set first=1..32 for a fixed split. Otherwise ids and rank define the
    sample. The bin 33 serves as a sentinel and is never queried.
    """
    if not 0 < k <= n:
        raise ValueError("Invalid quota")
    if first is not None:
        if not 1 <= first <= 32 or ids is not None or rank is not None:
            raise ValueError("Choose a fixed split or a pilot")
    else:
        ids = np.asarray(ids, dtype=int)
        if (not ids.ndim == 1 or len(ids) != len(np.unique(ids)) or len(ids) == 0
                or ids.min() < 0 or ids.max() >= n or not 1 <= rank <= len(ids)+1):
            raise ValueError("Invalid pilot or rank")
    cache = np.full((n, 33), -1, dtype=np.int8)
    calls = rounds = 0

    def ask(indices, j):
        nonlocal calls, rounds
        assert len(indices) > 0 and 1 <= j <= 32
        new = indices[cache[indices, j] < 0]
        if len(new):
            answers = np.asarray(query(new, j), dtype=bool)
            assert answers.shape == new.shape
            cache[new, j] = answers
            calls += len(new)
            rounds += 1
        return cache[indices, j].astype(bool)

    if first is None:
        first = min(sample_bin(ids, rank, ask), 32)
    info = dict(first=first, pilot_calls=calls)
    active = np.arange(n)
    weights = np.zeros(n)
    lo, hi = 0, 33
    remaining = k
    j = first
    while hi - lo > 1:
        wins = ask(active, j)
        npos = int(wins.sum())
        if j == first:
            info.update(positives=npos, under=int(j < 32 and npos < k))
        if npos > remaining:
            active, hi = active[wins], j
        else:
            weights[active[wins]] = 1.
            remaining -= npos
            if remaining == 0:
                break
            active, lo = active[~wins], j
        j = (hi + lo) // 2
    if remaining:
        weights[active] = remaining / len(active)
    info.update(calls=calls, rounds=rounds, per_case=calls/n)
    assert np.isclose(weights.sum(), k) and np.all((0 <= weights) & (weights <= 1))
    return weights, info


def reference_bins(bits, first):
    """Parallel independent search for all bin values, used only for checks."""
    n = len(bits)
    lo = np.zeros(n, dtype=np.int32)
    hi = np.full(n, 33, dtype=np.int32)
    mid = np.full(n, first, dtype=np.int32)
    while True:
        active = np.flatnonzero(hi - lo > 1)
        if not len(active):
            break
        left = bits[active, mid[active] - 1]
        hi[active[left]] = mid[active[left]]
        lo[active[~left]] = mid[active[~left]]
        mid = (lo + hi) // 2
    return hi

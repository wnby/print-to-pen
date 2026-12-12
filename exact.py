"""A dyadic filter that preserves the full-first inclusion vector for any answers.

The callable query(ids, level) is the only access to decisions. Its response
must be fixed for each (id, level). Each pair is requested at most once.
"""
import numpy as np

from opacity import select
from split_search import sample_bin, pilot_rank

DYADIC = (1, 2, 4, 8, 16, 32)


def strict_rank(n, k, a):
    """Use K marked items, since a strict excess over the quota is needed."""
    if not (1 <= a <= n and 1 <= k <= n):
        raise ValueError("Invalid sample or quota")
    if k == n:
        return a+1, 0.
    # pilot_rank treats its second argument minus one as the marked count.
    return pilot_rank(n, k+1, a)


def round_up(t):
    if not 1 <= t <= 33:
        raise ValueError("Expected a bin in 1..33")
    return min(32, 1 << (int(t)-1).bit_length())


def filter_exact(n, k, query, *, ids=None, first=None):
    """Return expected inclusion conditional on the pilot and a cost log.

    Use ids for a random pilot, or first for a fixed diagnostic level.
    """
    if not 1 <= k <= n or (ids is None) == (first is None):
        raise ValueError("Provide a valid quota and either a pilot or a fixed split")
    if first is not None and first not in DYADIC:
        raise ValueError("The filter must use a power of two")
    cache = np.full((n, 33), -1, dtype=np.int8)
    calls = rounds = 0

    def ask(group, j):
        nonlocal calls, rounds
        assert 1 <= j <= 32 and len(group)>0
        new = group[cache[group,j] < 0]
        if len(new):
            out = np.asarray(query(new,j))
            if out.shape!=new.shape or out.dtype!=np.bool_:
                raise ValueError("Callback must return one Boolean per case")
            cache[new,j] = out
            calls += len(new)
            rounds += 1
        return cache[group,j].astype(bool)

    rank, sampled = 0, 0
    if ids is not None:
        ids=np.asarray(ids)
        if (ids.ndim!=1 or not np.issubdtype(ids.dtype,np.integer) or len(ids)==0
                or len(np.unique(ids))!=len(ids) or ids.min()<0 or ids.max()>=n):
            raise ValueError("Invalid sample")
        rank,_=strict_rank(n,k,len(ids))
        sampled = sample_bin(ids,rank,ask) if rank<=len(ids) else 33
        first=round_up(sampled)
    info = dict(rank=rank, sampled=sampled, first=first, pilot_calls=calls)

    def finish(weights, fallback):
        assert abs(weights.sum()-k)<1.e-8 and np.all((0<=weights)&(weights<=1))
        return weights,dict(**info,calls=calls,rounds=rounds,at_full=int(first==32),
                            fallback=int(fallback),per_case=calls/n)

    if first==32:
        return finish(select(n,k,ask)[0],False)

    group=np.arange(n)
    # The leftmost path of the original tree is 32,16,...,2j,j.
    # Screen j first. Check its ancestors in their original top-down order.
    for level in [first]+[h for h in reversed(DYADIC) if h>first]:
        group = group[ask(group,level)]
        if len(group)<=k:
            return finish(select(n,k,ask)[0],True)

    # These and only these cases have original bin <= first.
    weights=np.zeros(n)
    lo, hi, remaining = 0, first, k
    while hi-lo>1:
        mid=(lo+hi)//2
        wins=ask(group,mid)
        count=int(wins.sum())
        if count>remaining:
            group,hi=group[wins],mid
        else:
            weights[group[wins]]=1.
            remaining-=count
            if not remaining:
                break
            group,lo=group[~wins],mid
    if remaining:
        weights[group]=remaining/len(group)
    return finish(weights,False)

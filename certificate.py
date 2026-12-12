"""Post-hoc cost of the smallest proof of a full-first inclusion vector.

The 32 binary entries in a row are unrestricted. This benchmark can see
the entire response table. It is not a deployable query strategy.
"""
from functools import lru_cache
import numpy as np


def certificate(bits, k):
    """Minimum revealed entries that force the same vector on every completion.

    The tree starts with a width query separating the sentinel, then bisects
    the lower width leaves. Widths below 32 allow brute-force unit tests.
    """
    n,width=bits.shape
    if not (1<=k<=n and width>0 and width&(width-1)==0 and bits.dtype==np.bool_):
        raise ValueError("Invalid Boolean matrix, width or quota")
    if k==n:
        return 0,0
    low=np.zeros(n,dtype=int)
    high=np.full(n,width+1,dtype=int)
    j=np.full(n,width,dtype=int)
    while np.any(high-low>1):
        ids=np.flatnonzero(high-low>1)
        good=bits[ids,j[ids]-1]
        high[ids[good]]=j[ids[good]]
        low[ids[~good]]=j[ids[~good]]
        j=(low+high)//2
    z=high
    h,t=map(int,np.sort(z)[k-1:k+1])

    @lru_cache(maxsize=None)
    def force(lo,hi):
        # Each internal node has a distinct query index. To force success,
        # either reveal that node and certify the realized child, or certify
        # both disjoint subtrees without revealing the node.
        def solve(l,r):
            if lo<=l and r<=hi:
                return np.zeros(n,dtype=int)
            if r<lo or l>hi:
                return np.full(n,width+1,dtype=int)  # greater than any finite cost
            split=width if r==width+1 else (l+r)//2
            a,b=solve(l,split),solve(split+1,r)
            return np.minimum(a+b,1+np.where(bits[:,split-1],a,b))
        return solve(1,width+1)

    if h==t:
        # A partial tie must remain at its exact bin. Other cases lie strictly
        # on its required side in every independent completion.
        counts=np.where(z<h,force(1,h-1),np.where(z>h,force(h+1,width+1),force(h,h)))
        assert counts.max()<=width
        return int(counts.sum()), h
    # With an integral cutoff there must be a common separating gap.
    choices=[]
    for boundary in range(h,t):
        counts=np.where(z<=boundary,force(1,boundary),force(boundary+1,width+1))
        assert counts.max()<=width
        choices.append((int(counts.sum()),boundary))
    return min(choices)

"""Independent integer-multiplicity recall calculations for follow-up studies."""
import csv
import gzip
from itertools import groupby
import math


def draws(root, ds, cluster, groups):
    expected=0
    with gzip.open(root/"cluster_counts.csv.gz","rt",encoding="utf8",newline="") as file:
        for row in csv.DictReader(file):
            if row["dataset"]!=ds or row["cluster"]!=cluster:
                continue
            weights=list(map(int,row["counts"].split()))
            assert len(weights)==groups and min(weights)>=0 and sum(weights)==groups
            assert int(row["draw"])==expected
            yield weights
            expected+=1
    assert expected==4000


def quantile(values, probability):
    x=sorted(values)
    z=(len(x)-1)*probability
    i=int(z)
    return x[i]+(x[math.ceil(z)]-x[i])*(z-i)


class Order:
    """A list of blocks with separate lists of total and positive group labels."""
    def __init__(self, index, failure, key):
        assert len(index)==len(failure)==len(key)
        self.buckets=[]
        for _,members in groupby(sorted(range(len(key)),key=key.__getitem__),key=key.__getitem__):
            cases=list(members)
            self.buckets.append(([index[i] for i in cases],[index[i] for i in cases if failure[i]]))

    def count(self, weights, k):
        hits=0
        get=weights.__getitem__
        for block,positive in self.buckets:
            n=weights[block[0]] if len(block)==1 else sum(map(get,block))
            if n==0:
                continue
            f=(n if positive else 0) if len(block)==1 else sum(map(get,positive))
            if n>=k:
                return hits + k*f/n
            k-=n
            hits+=f
        raise ValueError("insufficient observations")


def resamples(root, ds, cluster, universe, labels, y, rules):
    """Yield (n, k, f, recall per rule) without sorting any score twice."""
    mapping={v:i for i,v in enumerate(sorted(set(universe)))}
    groups=[mapping[x] for x in labels]
    positive=[i for i,b in zip(groups,y) if b]
    tables={key:Order(groups,y,scores) for key,scores in rules.items()}
    for w in draws(root,ds,cluster,len(mapping)):
        n=sum(map(w.__getitem__,groups))
        k=(n+4)//5
        f=sum(map(w.__getitem__,positive))
        yield n,k,f,({key:rule.count(w,k)/f for key,rule in tables.items()} if f else {})

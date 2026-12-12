"""Verify the two-probe comparison by independent integer set arithmetic."""
from collections import defaultdict
import csv
from fractions import Fraction as R
import gzip
import math
from itertools import combinations_with_replacement, product
from pathlib import Path
import sys


def rows(file):
    opener = gzip.open if file.suffix == ".gz" else open
    with opener(file, "rt", encoding="utf8", newline="") as stream:
        yield from csv.DictReader(stream)


def match(x,a):
    assert abs(float(x)-float(a))<1e-9,(x,a)


def size(mask):
    return bin(mask).count("1")


def field(v,small=False):
    if small:
        n=len(v)
    else:
        n=32
    if not v[-1]:
        return n+1
    i=0
    step=n//2
    while step:
        if not v[i+step-1]:
            i+=step
        step//=2
    return i+1


def distribution(keys,k):
    boundary=sorted(keys)[k-1]
    rest=R(k-sum(z<boundary for z in keys),keys.count(boundary))
    return [rest if v==boundary else int(v<boundary) for v in keys]


def boundary_pair(paths,k,z,record=None):
    c=sorted(z)[k-1]
    n=len(paths[0])
    a,b=(c,c-1) if c<=n else (n,0)
    # Pair of ascending keys. A word win is the preferred (False) value.
    actual=[(not v[a-1],not b or not v[b-1]) for v in paths]
    if c==n+1:
        ideal=[(v==c,True) for v in z]
    else:
        ideal=[(v>c,v>=c) for v in z]
    reversed_paths=[v!=sorted(v) for v in paths]
    diff=[p!=q for p,q in zip(actual,ideal)]
    assert all(not d or rev for d,rev in zip(diff,reversed_paths))
    source=distribution(z,k)
    assert source==distribution(ideal,k)
    target=distribution(actual,k)
    mass=sum(abs(x-y) for x,y in zip(source,target))/R(2)
    assert mass<=sum(diff)
    if record is not None:
        for key,x in [("cutoff",c),("adj_first",a),("adj_second",b),("code_changes",sum(diff)),
                      ("adj_mass",mass),("reversals",sum(reversed_paths))]:
            match(record[key],x)
    return source,target


def small():
    n=0
    paths=[list(p) for p in product([False,True],repeat=4)]
    for count in (1,2,3):
        for pool in combinations_with_replacement(paths,count):
            for k in range(1,count+1):
                boundary_pair(pool,k,[field(v,True) for v in pool])
                n+=1
    return n


def run(root):
    summary={(r["model"],r["dataset"]):r for r in rows(root/"two_rounds.csv")}
    assert len(summary)==18
    grid=defaultdict(dict)
    for r in rows(root/"two_round_rules.csv"):
        idx=(int(r["first"]),int(r["second"]))
        pool=grid[r["model"],r["dataset"]]
        assert idx not in pool
        pool[idx]=r
    assert set(grid)==set(summary)
    labels=[f"g{j:02d}" for j in range(1,32)]+["p"]
    consumed=defaultdict(list)
    for r in rows(root/"split_draws.csv"):
        if r["variant"]=="calibrated" and r["a"]=="32":
            consumed[r["model"],r["dataset"]].append((int(r["calls"]),R(r["recall"])))
    solutions={}
    for (model,ds),s in summary.items():
        pool=[r for r in rows(root/f"grid_{model}.csv.gz") if r["dataset"]==ds]
        assert len(pool) == len({r["uid"] for r in pool}) == {"scam": 1162, "rta": 1000}[ds]
        for r in pool:
            assert r["model"]==model and r["uid"]
            assert all(math.isfinite(float(r[q])) for q in ["b", "h"]+labels)
        raw=[r for r in pool if float(r["b"])>0]
        paths=[[float(r[j])<0 for j in labels] for r in raw]
        failures=[float(r["h"])<0 for r in raw]
        n,f=len(paths),sum(failures)
        assert 0 < f < n
        k=(n+4)//5
        assert [n,f,k]==[int(s[q]) for q in ("n","failures","k")]
        mask=(1<<n)-1
        y=sum(1<<i for i,t in enumerate(failures) if t)
        sets=[mask]+[sum(1<<i for i,v in enumerate(paths) if v[t]) for t in range(32)]
        rmap=grid[model,ds]
        sols=solutions[model,ds]={}
        assert len(rmap)==1024
        for j in range(1,33):
            a=sets[j]
            cnt=size(a)
            for h in range(33):
                if h==j:
                    continue
                b=sets[h]
                # Sorting all four two-bit cells is equivalent to asking only
                # the second bit of the unique group containing the cutoff.
                before=0
                hits=R(0)
                for cell in (a&b,a&~b,b&~a,mask&~(a|b)):
                    num=size(cell)
                    if num:
                        hits+=R(size(cell&y)*min(num,k-before),num)
                        before+=num
                    if before>=k:
                        break
                q=n+(0 if h==0 or cnt==k or k==n else cnt if cnt>k else n-cnt)
                rule=rmap[j,h]
                assert R(rule["hit_fraction"])==hits and int(rule["calls"])==q
                assert (int(rule["n"]),int(rule["failures"]),int(rule["k"]))==(n,f,k)
                match(rule["recall"],hits/f)
                sols[j,h]=(hits,q)
        draws=consumed[model,ds]
        assert len(draws)==256
        budget=R(sum(t[0] for t in draws),len(draws))
        recall=sum(t[1] for t in draws)/len(draws)
        assert R(s["budget_calls"])==budget
        match(s["sample_per_case"],budget/n)
        match(s["sample_recall"],recall)
        def key(which):
            return int(s[which+"_first"]),int(s[which+"_second"])
        weight=R(s["right_weight"])
        assert 0<=weight<=1
        def combine(idx):
            return (1-weight)*sols[key("left")][idx]+weight*sols[key("right")][idx]
        optimum,cost=combine(0),combine(1)
        assert optimum==R(s["hindsight_hits"]) and cost==R(s["hindsight_calls"]) and cost<=budget
        match(s["hindsight_per_case"],cost/n)
        match(s["hindsight_recall"],optimum/f)
        match(s["gap_pp"],100*(recall-optimum/f))
        # Exact dual feasibility and complementary slackness. No hull code.
        price=R(s["hits_per_call_slope"])
        assert price>=0 and price*(budget-cost)==0
        for hits,q in sols.values():
            assert hits-price*q<=optimum-price*budget
        best=max((v[0],-v[1],j,h) for (j,h),v in sols.items() if v[1]<=budget)
        assert key("deterministic")==best[-2:]
        assert int(s["deterministic_calls"])==-best[1]
        match(s["deterministic_recall"],best[0]/f)
        z=[field(v) for v in paths]
        original,new=boundary_pair(paths,k,z,s)
        expected=sum(w for w,fail in zip(new,failures) if fail)
        prior=sum(w for w,fail in zip(original,failures) if fail)
        assert expected==sols[key("adj")][0]==R(s["adj_hits"])
        match(s["adj_recall"],expected/f)
        match(s["adj_per_case"],sols[key("adj")][1]/n)
        match(s["adj_gap_pp"],100*(expected-prior)/f)
    for (m,d),s in summary.items():
        source=solutions[m,"rta" if d=="scam" else "scam"]
        win=max((v[0],-v[1],j,h) for (j,h),v in source.items())[-2:]
        assert win==(int(s["source_first"]),int(s["source_second"]))
        h,q=solutions[m,d][win]
        assert q==int(s["source_calls"])
        match(s["source_recall"],h/int(s["failures"]))
        match(s["source_per_case"],q/int(s["n"]))
    print(f"Verified {len(summary)*1024:,} fixed rules, all source choices, exact mixture certificates and "
          f"{small():,} small adjacent-cutoff checks.")


if __name__=="__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path("results"))

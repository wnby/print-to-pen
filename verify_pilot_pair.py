"""Independent check of every pilot pair using exact rational weights and query sets."""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
import math
from pathlib import Path
from statistics import mean
import sys

from verify_search import DATA, MODELS, records, same
from verify_split import bin_number, rank_target, requests


METHODS = ("adj7","toward7","toward10","stop2","sample")


def blocks(keys, k):
    """All cases in the boundary block have the same rational inclusion."""
    cut=sorted(keys)[k-1]
    low=sum(key<cut for key in keys)
    rate=Fraction(k-low,keys.count(cut))
    return [int(key<cut) if key!=cut else rate for key in keys]


def independently(paths, labels, k):
    n=len(paths)
    ids=set(range(n))
    flags={j:{i for i,t in enumerate(paths) if t[j-1]} for j in range(1,33)}
    flags.update({0:set(),33:ids})
    full=[bin_number(p,32) for p in paths]
    base=blocks(full,k)
    f=sum(labels)

    @lru_cache(maxsize=None)
    def pool(method,pivot):
        first=pivot if method in ("adj7","toward7") else min(pivot,32)
        count=len(flags[first])
        rem=flags[first] if count>k else ids-flags[first]
        second=0
        if count!=k and k<n:
            if method=="adj7":
                second=first-1
            elif method.startswith("toward"):
                second=first+1 if count<k else first-1
            elif count<k and first<32:
                second=(first+33)//2
            elif count>k and first>1:
                second=first//2
        if second==33:
            second=0
        if method=="sample":
            keys=[bin_number(p,first) for p in paths]
            plan=requests(keys,ids,k,first)
            assert list(plan)[:2]==([first,second] if second else [first])
        else:
            # Extra comparisons inside a fully selected or fully excluded
            # first-bit block cannot affect any inclusion probability.
            keys=[(i not in flags[first],i not in flags[second]) for i in range(n)]
            plan={first:ids} if first<33 else {}
            if second:
                plan[second]=rem
        w=blocks(keys,k)
        positive=sum(v for b,v in zip(labels,w) if b)
        mass=sum(abs(a-b) for a,b in zip(w,base))/2
        return plan,dict(first=first,second=second,positives=count,
                         recall=Fraction(positive,f),mass=mass,
                         changed=sum(a!=b for a,b in zip(base,w)))

    def check(case_ids,method):
        r=rank_target(n,k,32,"empirical" if method in ("adj7","toward7") else "calibrated")[0]
        c=sorted(full[i] for i in case_ids)[r-1]
        pilot=requests(full,case_ids,r,32,True)
        plan,result=pool(method,c)
        charged=sum(len(s) for s in pilot.values())
        fresh=[members-pilot.get(q,set()) for q,members in plan.items()]
        cost=charged+sum(len(s) for s in fresh)
        result=dict(result)
        result.update(rank=r,pilot_bin=c,pilot_calls=charged,calls=cost,rounds=len(pilot)+sum(map(bool,fresh)),
                      per_case=cost/n,n=n,k=k,failures=f)
        return result
    return check


def run(root):
    data={}
    for x in records(root,"pilot_pair_draws.csv.gz"):
        key=x["dataset"],x["model"],int(x["trial"]),x["method"]
        assert key not in data
        data[key]=x
    assert len(data)==25600
    trials={}
    for r in records(root,"split_draws.csv"):
        if r["variant"]=="calibrated" and r["a"]=="32":
            trials[r["dataset"],r["model"],int(r["trial"])]=r
    for r in records(root,"confirmation_draws.csv"):
        trials[r["dataset"],"conv",int(r["trial"])]=r
    assert len(trials)==5120
    summary=list(records(root,"pilot_pair.csv"))
    assert len(summary)==100
    means={(x["dataset"],x["model"],x["method"]):x for x in summary}
    counts=defaultdict(lambda:[0,0,0,0])
    for m in (*MODELS,"conv"):
        rows=list(records(root,"grid_"+m+".csv.gz"))
        assert len(rows)==2162 and all(row["model"]==m for row in rows)
        for ds,total in DATA.items():
            panel="main" if m in MODELS[:6] else ("conv" if m=="conv" else "extra")
            cols=[f"g{i:02d}" for i in range(1,32)]+["p"]
            raw=[x for x in rows if x["dataset"]==ds]
            assert len(raw)==len({x["uid"] for x in raw})==total
            assert [x["uid"] for x in raw]==sorted(x["uid"] for x in raw)
            assert all(math.isfinite(float(x[s])) for x in raw for s in cols+["b","h"])
            sel=[x for x in raw if float(x["b"])>0]
            paths=[[float(x[c])<0 for c in cols] for x in sel]
            y=[float(x["h"])<0 for x in sel]
            n=len(paths)
            assert 0<sum(y)<n
            calc=independently(paths,y,(n+4)//5)
            totals=defaultdict(lambda:defaultdict(list))
            for t in range(256):
                original=trials[ds,m,t]
                ids=set(map(int,original["members"].split()))
                assert len(ids)==32 and min(ids)>=0 and max(ids)<n
                policies={name:calc(ids,name) for name in METHODS}
                target=policies["sample"]
                prefix="sample_" if m=="conv" else ""
                for j in ("calls","rounds","recall","per_case"):
                    same(target[j],original[prefix+j])
                for name,fields in policies.items():
                    row=data[ds,m,t,name]
                    assert row["panel"]==panel
                    fields["sample_gain_pp"]=100*(target["recall"]-fields["recall"])
                    assert set(fields)==set(row)-{"panel","dataset","method","trial","model"}
                    for key,value in fields.items():
                        same(row[key],value)
                        totals[name][key].append(value)
                assert target["calls"]>=policies["stop2"]["calls"]
            for name in METHODS:
                tab=means[ds,m,name]
                assert tab["panel"]==panel
                for key in set(tab)-{"panel","dataset","model","method"}:
                    same(tab[key],mean(totals[name][key]))
                row=counts[(panel,name)]
                row[0]+=1
                cheaper=sum(totals[name]["calls"])<sum(totals["sample"]["calls"])
                gain=sum(totals[name]["sample_gain_pp"])
                row[1]+=int(cheaper)
                row[2]+=int(cheaper and gain<=0)
                row[3]+=int(gain>0)
    print("Verified 25,600 policies, 5,120 samples and 100 pooling rows.")
    print("Counts by policy (total pools, cheaper, cheaper and at least as much recall, higher recall with Sample)")
    for k,v in counts.items():
        if k[1]!="sample":
            print(*k,*v)
    return counts


if __name__=="__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path("results"))

"""Read the stored resamples without a numerical library or an RNG.

Rebuild the two main margin rankings and flag-then-blank on every primary
resample. Check published panel intervals against the per-draw metric columns.
"""
import csv
import gzip
from collections import defaultdict
from pathlib import Path
import sys


def rows(root,name):
    p=root/name
    reader=gzip.open if p.suffix==".gz" else open
    with reader(p,"rt",encoding="utf8",newline="") as f:
        yield from csv.DictReader(f)


def close(x,y):
    assert abs(float(x)-float(y)) < 1e-9,(x,y)


def quantile(ordered,p):
    h=(len(ordered)-1)*p
    i=int(h)
    return ordered[i]+(h-i)*(ordered[i+1]-ordered[i])


def prepare(root,ds,group):
    raw=[r for r in rows(root,ds+".csv.gz") if r["prompt"]=="ensemble"]
    labels=sorted(set(r[group] for r in raw))
    ix={name:i for i,name in enumerate(labels)}
    panel=defaultdict(list)
    for r in raw:
        if float(r["b"])>0:
            panel[r["model"]].append((float(r["b"]),float(r["p"]),float(r["h"])<0,ix[r[group]]))
    assert len(panel)==6
    outputs=[]
    for data in panel.values():
        assert len({r[0] for r in data})==len({r[1] for r in data})==len(data)
        n=[v[3] for v in data]
        f=[v[3] for v in data if v[2]]
        rules=[]
        for key in (lambda v:v[0],lambda v:v[1],lambda v:(v[1]>=0,v[0])):
            rules.append([(v[3],v[2]) for v in sorted(data,key=key)])
        outputs.append((n,f,rules))
    return len(labels),outputs


def scores(models,weights):
    out=[0.,0.,0.]
    for n,f,rules in models:
        total=sum(map(weights.__getitem__,n))
        failures=sum(map(weights.__getitem__,f))
        k=(total+4)//5
        for q,rule in enumerate(rules):
            hits=used=0
            for i,fail in rule:
                avail=weights[i]
                if used+avail>=k:
                    if fail:
                        hits+=k-used
                    break
                used+=avail
                if fail:
                    hits+=avail
            out[q]+=hits/failures
    return [v/len(models) for v in out]


def verify(root):
    tab=defaultdict(list)
    levels={}
    previous=None
    for r in rows(root,"cluster_counts.csv.gz"):
        ds,g=r["dataset"],r["cluster"]
        if previous!=(ds,g):
            assert (ds,g) not in tab
            size,models=prepare(root,ds,g)
            previous=(ds,g)
            levels[ds,g]=size
        w=list(map(int,r["counts"].split()))
        assert min(w)>=0 and len(w)==sum(w)==size
        assert int(r["draw"])==len(tab[ds,g])
        assert int(r["seed"])==20261212+100*(ds=="rta")+(g=="object")
        tab[ds,g].append(scores(models,w))
    assert len(tab)==4 and all(len(v)==4000 for v in tab.values())
    index=defaultdict(int)
    for r in rows(root,"crossed_counts.csv.gz"):
        ds,g=r["dataset"],r["cluster"]
        w=list(map(int,r["counts"].split()))
        assert min(w)>=0 and sum(w)==len(w)==levels[ds,g]
        assert int(r["draw"])==index[ds,g] and int(r["seed"])==3109+(ds=="rta")
        index[ds,g]+=1
    assert tab.keys()==index.keys() and set(index.values())=={4000}
    values=defaultdict(list)
    for r in rows(root,"cluster_metrics.csv.gz"):
        ds,g=r.pop("dataset"),r.pop("cluster")
        i=int(r.pop("draw"))
        for x,k in zip(tab[ds,g][i],("blank","print","flag_blank")):
            close(r[k+"_recall"],x)
        for col,v in r.items():
            assert len(values[ds,g,col])==i
            values[ds,g,col].append(float(v))
    assert all(len(v)==4000 for v in values.values())
    checked=0
    for r in rows(root,"intervals.csv"):
        if r["model"]!="macro":
            continue
        ds,g,c,measure=r["dataset"],r["cluster"],r["comparison"],r["metric"]
        left,_,right=c.partition("-")
        a=values[ds,g,left+"_"+measure]
        if right:
            b=values[ds,g,right+"_"+measure]
            a=[x-y for x,y in zip(a,b)]
        assert len(a)==4000==int(r["draws"]) and int(r["n_clusters"])==levels[ds,g]
        ordered=sorted(a)
        close(quantile(ordered,.025),r["low"])
        close(quantile(ordered,.975),r["high"])
        checked+=1
    assert checked==224
    print(f"Verified 16,000 paired cluster draws, 16,000 crossed count rows, "
          f"48,000 independently recalculated panel recalls and {checked} panel intervals.")


if __name__=="__main__":
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path("results"))

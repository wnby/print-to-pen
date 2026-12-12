"""Recreate every timed request and inclusion decision from its binary transcript."""
import json
import math
from collections import defaultdict
from pathlib import Path
import statistics
import sys
from verify_search import records, same, DATA


def replay(n,k,members,seq):
    seen = {}
    batches = steps = 0
    active = list(range(n))

    def ask(ids,j):
        nonlocal steps, batches
        fresh = [q for q in ids if (q,j) not in seen]
        if fresh:
            asked = seq[steps]
            assert [(q,j) for q in fresh] == [(q,j2) for q,j2,_ in asked]
            for q,j2,b in asked:
                assert 0 < j2 <= 32 and (q,j2) not in seen and b!=0 and math.isfinite(b)
                seen[q,j2] = b < 0
            steps += 1
            batches += (len(asked)+31)//32
        return [q for q in ids if seen[q,j]], [q for q in ids if not seen[q,j]]

    j = 32
    if members:
        group = members
        rank = 10
        lo,hi = 0,33
        while hi-lo>1:
            yes,no=ask(group,j)
            if len(yes)>=rank:
                group,hi=yes,j
            else:
                group,lo=no,j
                rank-=len(yes)
            j=(lo+hi)//2
        j=min(32,hi)
    start=j
    lower,upper=0,33
    chosen=set()
    while upper-lower>1:
        success,rest=ask(active,j)
        if len(success)+len(chosen)>k:
            active,upper=success,j
        else:
            chosen.update(success)
            active,lower=rest,j
            if len(chosen)==k:
                break
        j=(lower+upper)//2
    p=[float(i in chosen) for i in range(n)]
    if k>len(chosen):
        for i in active:
            p[i]=(k-len(chosen))/len(active)
    assert steps==len(seq) and len(seen)==sum(map(len,seq.values()))
    return p,start,steps,len(seen),batches


def check(root, source=None):
    if source is None:
        source=root
    config=json.loads((root/"timing_config.json").read_text(encoding="utf8"))
    assert config["max_batch"] == 32 and config["precision"] == "FP32"
    assert config["measured_pairs"] == 12 and config["warmup_pairs"] == 1
    tab = list(records(root,"timing_outcomes.csv.gz"))
    assert len(tab)==sum(DATA.values())
    group = defaultdict(dict)
    for ds in DATA:
        rows = [r for r in tab if r["dataset"]==ds]
        main = {r["uid"]:(r["object"],r["word"]) for r in records(source,ds+".csv.gz")}
        assert len(rows)==len(main)==DATA[ds]
        assert [r["uid"] for r in rows]==sorted(main)
        for r in rows:
            assert main[r["uid"]]==(r["object"],r["word"])
            assert all(math.isfinite(float(r[x])) and float(r[x])!=0 for x in ("b","h"))
            if float(r["b"])>0:
                group[ds][r["uid"]]=float(r["h"])<0
    index = {ds:{u:i for i,u in enumerate(g)} for ds,g in group.items()}
    seq=defaultdict(lambda:defaultdict(list))
    prob=defaultdict(dict)

    def tag(r):
        return r["dataset"],int(r["trial"]),r["method"]

    for row in records(root,"timing_decisions.csv.gz"):
        seq[tag(row)][int(row["step"])].append((index[row["dataset"]][row["uid"]],
                                                int(row["level"]),float(row["margin"])))
    for row in records(root,"timing_weights.csv.gz"):
        assert row["uid"] not in prob[tag(row)]
        prob[tag(row)][row["uid"]]=float(row["prob"])
    observations = {}
    total=0
    for order,row in enumerate(records(root,"timing_runs.csv")):
        key=ds,t,m=tag(row)
        assert key not in observations and t in range(-1,12) and m in ("full","sample")
        d=list(DATA).index(ds)
        assert (order//26, order%26//2-1, order%2+1)==(d,t,int(row["position"]))
        assert int(row["position"])==1+(int(m=="sample")^((t+d)%2))
        n,k=int(row["n"]),int(row["k"])
        assert n==len(group[ds]) and k==(n+4)//5 and sum(group[ds].values())>0
        ids=list(map(int,row["members"].split()))
        if m=="sample":
            assert len(ids)==len(set(ids))==32 and min(ids)>=0 and max(ids)<n
            assert int(row["seed"])==341000+100*d+t
            assert int(row["rank"])==10
            for rank in (9,10):
                tail=sum(math.comb(k-1,x)*math.comb(n-k+1,32-x) for x in range(rank,33))
                assert (10*tail <= math.comb(n,32))==(rank==10)
            # The sample_bin code retains the original order, recorded as its first request.
            sampled_order=[idx for idx,j,v in seq[key][0]]
            assert sorted(sampled_order)==ids
            ids=sampled_order
        else:
            assert not ids and row["seed"]=="" and int(row["rank"])==0
        p,first,rounds,count,batches=replay(n,k,ids,seq[key])
        assert (first,rounds,count,batches)==tuple(int(row[s]) for s in ("first","rounds","calls","batches"))
        assert len(prob[key])==n
        for i,u in enumerate(group[ds]):
            same(prob[key][u],p[i])
        hits=sum(p[i] for i,y in enumerate(group[ds].values()) if y)
        sec=int(row["elapsed_ns"])/1.e9
        assert sec>0
        observations[key]=dict(seconds=sec,rounds=rounds,calls=count,batches=batches,first=first,
                               per_case=count/n,hits=hits,recall=hits/sum(group[ds].values()))
        total+=count
    assert len(observations)==len(seq)==len(prob)==52
    pairs=list(records(root,"timing_pairs.csv"))
    assert len(pairs)==len({(r["dataset"],int(r["trial"])) for r in pairs})==24
    for r in pairs:
        ds,t=r["dataset"],int(r["trial"])
        assert t in range(12)
        n=len(group[ds])
        assert (int(r["n"]),int(r["k"]),int(r["failures"]))==(n,(n+4)//5,sum(group[ds].values()))
        for m in ("full","sample"):
            for field,v in observations[ds,t,m].items():
                same(r[m+"_"+field],v)
        same(r["ratio"],float(r["sample_seconds"])/float(r["full_seconds"]))
        same(r["sample_faster"],int(float(r["sample_seconds"])<float(r["full_seconds"])))
        same(r["abs_gap"],abs(float(r["sample_recall"])-float(r["full_recall"])))
    summary=list(records(root,"timing_summary.csv"))
    assert len(summary)==len(DATA) and {r["dataset"] for r in summary}==set(DATA)
    for r in summary:
        ds=r["dataset"]
        rows=[g for g in pairs if g["dataset"]==ds]
        assert int(r["n_pairs"])==len(rows)
        for col in ("n","k","failures"):
            same(r[col],rows[0][col])
        assert set(int(g["trial"]) for g in rows)==set(range(12))
        for k,v in r.items():
            if k.startswith(("mean_","median_")):
                operation,field=k.split("_",1)
                same(v,getattr(statistics,operation)(float(g[field]) for g in rows))
        same(r["faster"],sum(float(g["ratio"])<1 for g in rows))
        same(r["aggregate_ratio"],sum(float(g["sample_seconds"]) for g in rows) /
             sum(float(g["full_seconds"]) for g in rows))
    print(config["checkpoint"],"verified",total,"additional image decisions in 24 timed pairs and 2 warm-up pairs.")
    return total


if __name__=="__main__":
    check(Path(sys.argv[1]) if len(sys.argv)>1 else Path("results"),
          Path(sys.argv[2]) if len(sys.argv)>2 else None)

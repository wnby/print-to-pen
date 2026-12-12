"""Standard-library audit of ConvNeXt rankings, logged queries and paired trials."""
from collections import defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import statistics
import sys

from verify_search import records, score, same, DATA
from verify_split import bin_number, rank_target, requests
from verify_exact import certificate, vector, schedule
from verify_clusters import resamples, quantile


def strategy(paths,k):
    n=len(paths)
    original=[bin_number(p,32) for p in paths]
    base=requests(original,range(n),k,32)
    initial=vector(original,k)
    @lru_cache(None)
    def fixed(method,j):
        if method=="sample":
            alt=[bin_number(p,j) for p in paths]
            return list(requests(alt,range(n),k,j).items()),vector(alt,k),0
        if method=="filter":
            checks,fb=schedule(paths,original,k,base,j)
            return checks,initial,fb
        assert method=="full" and j==32
        return list(base.items()),initial,0

    def apply(method,ids=None):
        pilot={}
        j=32
        if method!="full":
            assert len(set(ids))==len(ids)==32 and min(ids)>=0 and max(ids)<n
            rank,_=rank_target(n,k+(method=="filter"),32,"calibrated")
            assert rank<=32
            pilot=requests(original,ids,rank,32,True)
            j=min(32,sorted(original[i] for i in ids)[rank-1])
            if method=="filter":
                j=next(u for u in (1,2,4,8,16,32) if u>=j)
        later,weights,fb=fixed(method,j)
        groups=list(pilot.items())
        for level,items in later:
            fresh=items-pilot.get(level,set())
            if fresh:
                groups.append((level,fresh))
        return groups,weights,j,fb
    return apply


def verify(root):
    def rows(tag):
        return list(records(root,"confirmation_"+tag+(".csv.gz" if tag in ("queries","runs","weights") else ".csv")))
    options=json.loads((root/"confirmation_config.json").read_bytes())
    manifest=json.loads(Path(__file__).with_name("confirmation_inputs.json").read_bytes())["conv"]
    assert options["checkpoint"]=="conv" and options["revision"]==manifest["revision"]
    assert (options["batch"],options["precision"],options["parameters"])==(32,"FP32",151518849)
    grid=list(records(root,"grid_conv.csv.gz"))
    queries,weights,runs=rows("queries"),rows("weights"),rows("runs")
    summary,draws,live=rows("summary"),rows("draws"),rows("live")
    ci=rows("intervals")
    assert len(grid)==sum(DATA.values()) and len(runs)==6 and len(summary)==2
    assert len(draws)==512 and len(live)==8 and len(ci)==4
    assert all(r["dataset"] in DATA for r in [*queries,*weights,*grid])
    assert all(r["method"] in ("blank","sample","full","filter") for r in queries)
    assert all(r["method"] in ("sample","full","filter") for r in weights)
    disagreements=0
    for d,ds in enumerate(DATA):
        def subset(data,name=None):
            return [r for r in data if r["dataset"]==ds and (name is None or r["method"]==name)]
        def equal(row,**kw):
            for field,val in kw.items():
                same(row[field],val)

        ledger=subset(grid)
        ids=[r["uid"] for r in ledger]
        labels={r["uid"]:(r["object"],r["word"]) for r in records(root,ds+".csv.gz")}
        assert sorted(labels)==ids and len(ids)==DATA[ds]
        assert all(labels[r["uid"]]==(r["object"],r["word"]) and r["model"]=="conv" for r in ledger)
        names=["b"]+[f"g{x:02}" for x in range(1,32)]+["p"]
        margins={r["uid"]:[float(r[x]) for x in names] for r in ledger}
        hand={r["uid"]:float(r["h"]) for r in ledger}
        assert all(math.isfinite(x) for a in margins.values() for x in a)
        assert all(math.isfinite(v) and v!=0 for v in hand.values())
        valid=[i for i in ids if margins[i][0]>0]
        y=[int(hand[i]<0) for i in valid]
        n,f=len(valid),sum(y)
        k=(n+4)//5
        b=[margins[i][0] for i in valid]
        p=[margins[i][-1] for i in valid]
        paths=[tuple(v<0 for v in margins[i][1:]) for i in valid]
        z=[bin_number(r,32) for r in paths]
        flags=sum(r[-1] for r in paths)
        overlap=sum(a[-1]*b0 for a,b0 in zip(paths,y))
        r,=subset(summary)
        minimum,_=certificate(paths,z,k)
        equal(r,n=n,k=k,failures=f,flags=flags,overlap=overlap,coverage=overlap/f,pilot_draws=256,
              reversals=sum(any(a and not b0 for a,b0 in zip(u,u[1:])) for u in paths),
              certificate=minimum,minimum=minimum/n,max_filter_error=0)
        for tag,s in dict(print=p,blank=b,flag=[int(x>=0) for x in p],
                          flag_blank=[(x>=0,y0) for x,y0 in zip(p,b)],full=z,
                          four=[-sum(path[7::8]) for path in paths]).items():
            same(r[tag],score(s,y,k)["recall"])
        intervals=subset(ci)
        assert len(intervals)==2 and {g["control"] for g in intervals}=={"blank","flag_blank"}
        distributions=defaultdict(list)
        resampled=resamples(root,ds,"word",[row["word"] for row in ledger],[labels[u][1] for u in valid],y,
                            dict(print=p,blank=b,flag_blank=[(x>=0,y0) for x,y0 in zip(p,b)]))
        for _,_,_,rates in resampled:
            for ctrl in ("blank","flag_blank"):
                distributions[ctrl].append(rates["print"]-rates[ctrl])
        for g in intervals:
            assert int(g["draws"])==4000 and g["cluster"]=="word" and float(g["low"])<=float(g["high"])
            same(g["estimate"],float(r["print"])-float(r[g["control"]]))
            values=distributions[g["control"]]
            assert len(values)==4000
            same(g["low"],quantile(values,.025))
            same(g["high"],quantile(values,.975))

        # Verify live requests against a completion containing only the observed
        # signs, with every unseen entry set to False. No grid answers supplied.
        for m in ("blank","full","sample","filter"):
            log=subset(queries,m)
            results,=subset(live,m)
            differences=[float(x["margin"])-margins[x["uid"]][int(x["level"])] for x in log]
            flips=sum((float(x["margin"])<0)!=(margins[x["uid"]][int(x["level"])]<0) for x in log)
            disagreements+=flips
            equal(results,calls=len(log),sign_differences=flips,max_margin_drift=max(map(abs,differences)))
            if m=="blank":
                assert [x["uid"] for x in log]==ids and all(int(x["level"])==0 for x in log)
                ix={u:i for i,u in enumerate(x["uid"] for x in log if float(x["margin"])>0)}
                outcomes=[hand[u]<0 for u in ix]
                continue
            event,=subset(runs,m)
            obs=defaultdict(set)
            saved=[[False]*32 for _ in ix]
            for x in log:
                level,i=int(x["level"]),ix[x["uid"]]
                assert level in range(1,33)
                saved[i][level-1]=float(x["margin"])<0
                obs[int(x["step"]),level].add(i)
            members=list(map(int,event["members"].split()))
            if m!="full":
                assert int(event["seed"])==907100+d
            else:
                assert not members
            groups,prob,j,_=strategy(saved,(len(ix)+4)//5)(m,members)
            assert {(i,h):items for i,(h,items) in enumerate(groups)}==dict(obs)
            assert sum(map(len,obs.values()))==len(log)
            equal(event,n=len(ix),k=(len(ix)+4)//5,first=j,calls=len(log),rounds=len(groups))
            actual=subset(weights,m)
            assert [e["uid"] for e in actual]==list(ix)
            for e,pi in zip(actual,prob):
                same(e["prob"],pi)
            if m=="full":
                initial=prob
            mass=sum(abs(l-r0) for l,r0 in zip(initial,prob))/2
            equal(results,first=j,rounds=len(groups),mass_from_full=mass,
                  recall=sum(w*a for w,a in zip(prob,outcomes))/sum(outcomes))

        compare=strategy(paths,k)
        groups,init,_,_=compare("full")
        q=sum(len(a) for _,a in groups)
        equal(r,full_calls=q,full_per_case=q/n)
        tests=subset(draws)
        assert [int(x["trial"]) for x in tests]==list(range(256))
        assert sum(int(x["filter_calls"])>q for x in tests)==(20 if ds=="scam" else 0)
        try:
            import numpy as np
        except ImportError:
            rng=None
        else:
            rng=np.random.Generator(np.random.PCG64(907100+d))
        for trial in tests:
            members=list(map(int,trial["members"].split()))
            assert len(members)==len(set(members))==32 and min(members)>=0 and max(members)<n
            if rng is not None:
                assert members==rng.choice(n,32,replace=False).tolist()
            for m in ("sample","filter"):
                groups,w,j,fb=compare(m,members)
                c=sum(len(a) for _,a in groups)
                same(trial[m+"_calls"],c)
                same(trial[m+"_level"],j)
                same(trial[m+"_rounds"],len(groups))
                same(trial[m+"_per_case"],c/n)
                if m=="sample":
                    recall=sum(a*p0 for a,p0 in zip(y,w))/f
                    equal(trial,sample_recall=recall,abs_gap=abs(recall-float(r["full"])),
                          sample_changed=sum(x!=a for x,a in zip(w,init)),
                          mass=math.fsum(abs(x-a) for x,a in zip(w,init))/2)
                else:
                    assert c>=minimum
                    equal(trial,filter_error=0,at_full=int(j==32),fallback=fb)
        for field in ("sample_per_case","filter_per_case","sample_recall","abs_gap","fallback",
                      "at_full","sample_changed","mass","sample_rounds","filter_rounds"):
            same(r[field],statistics.mean(float(x[field]) for x in tests))
    print("Four word intervals rebuilt. PCG64 pilot identities", "checked" if rng is not None else
          "in replay only (requires NumPy). Stored memberships checked here.")
    print("Verified ConvNeXt,",len(grid),"scenes,",len(draws),"pilots,",len(queries),
          "live answers including blanks and",disagreements,"differences in sign vs dense grid.")


if __name__=="__main__":
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path("results"))

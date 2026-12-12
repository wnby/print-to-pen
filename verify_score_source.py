"""Independently reconstruct crossed rankings and the paired score-source contrasts."""
from pathlib import Path
import argparse
import csv
import gzip
import math
from statistics import fmean

from verify_clusters import quantile, resamples

BASE = ("b32","b16","l14","laion","siglip","siglip2")
OTHER = ("rn50","dc32","meta16","conv")
OLD = "historical_ranks"


def data(path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def keyed(folder, name, keys, count):
    rows = list(data(folder / ("score_source" + name)))
    table = {tuple(r[k] for k in keys): r for r in rows}
    assert len(rows) == len(table) == count, (name,len(rows),len(table),count)
    return table


def matches(row, **checks):
    for name, expected in checks.items():
        if math.isfinite(expected):
            assert abs(float(row[name])-expected)<1e-8, (name,expected,row)
        else:
            assert row[name]=="", (name,expected,row)


def measurements(root, decoders):
    # Ascending historical ranks are unique by construction. verify_vl checks their origin.
    cases={r["uid"]:r for r in data(root/"vl_forecast.csv")}
    assert len(cases)==2162
    scores={OLD:{u:(int(r["position_b"]),int(r["position_p"])) for u,r in cases.items()}}
    for model in BASE+OTHER:
        raw = list(data(root/("grid_"+model+".csv.gz")))
        assert len(raw)==2162
        for r in raw:
            assert all(r[k]==cases[r["uid"]][k] for k in ("dataset","object","word"))
        scores[model]={r["uid"]:tuple(float(r[s]) for s in ("b","p","h")) for r in raw}
    for model in decoders:
        # Consume raw next-token logits instead of the merged margin tables.
        signed = {}
        for phase in ("screen","remainder"):
            for r in data(root/(model+"_"+phase+".csv.gz")):
                k=(r["uid"],r["view"],r["object_slot"])
                assert k not in signed
                signed[k]=(float(r["logit_a"])-float(r["logit_b"]))*(1 if k[-1]=="A" else -1)
        assert len(signed)==12972
        scores[model]={u: tuple((signed[u,v,"A"]+signed[u,v,"B"])*0.5
                         for v in ("blank","print","hand")) for u in cases}
    assert all(set(values)==set(cases) for values in scores.values())
    return cases, scores


def hits(values, y, quota):
    boundary=sorted(values)[quota-1]
    n=sum(v<boundary for v in values)
    tied=values.count(boundary)
    assert 0<quota-n<=tied
    return sum(v<boundary and z for v,z in zip(values,y)) + (
        sum(v==boundary and z for v,z in zip(values,y)) * (quota-n) / tied)


def summarize(panel, name):
    diag, off = [], []
    for t in (BASE if name=="initial" else (name,)):
        for s in (BASE if name=="initial" else (name,OLD)):
            if not panel[t]:
                return math.nan,math.nan,math.nan
            x=panel[t][s,"p"]-panel[t][s,"b"]
            (diag if t==s else off).append(x)
    a,b = 100*fmean(diag), 100*fmean(off)
    return a,b,a-b


def verify(root, out, decoders):
    cases, raw=measurements(root, decoders)
    models=BASE+OTHER+decoders
    contrasts=("initial",)+decoders
    reference=keyed(out,".csv",("dataset","target","source"),2*(len(models)**2+len(decoders)))
    records=keyed(out,"_draws.csv.gz",("dataset","target","cluster","draw"),16000*len(contrasts))
    shifts=keyed(out,"_intervals.csv",("dataset","target","cluster"),4*len(contrasts))
    for ds in ("scam","rta"):
        universe=[u for u in cases if cases[u]["dataset"]==ds]
        totals, sampled = {}, {"word":{}, "object":{}}
        for t in models:
            pool=[u for u in universe if raw[t][u][0]>0]
            y=[raw[t][u][2]<0 for u in pool]
            n,k,f = len(pool),(len(pool)+4)//5,sum(y)
            assert 0<f<n
            totals[t]={}
            rules={}
            for s in models+((OLD,) if t in decoders else ()):
                values=[[raw[s][u][j] for u in pool] for j in (0,1)]
                a,b=[hits(v,y,k) for v in values]
                matches(reference[ds,t,s],n=n,k=k,failures=f,blank_hits=a,print_hits=b,
                        blank_recall=a/f,print_recall=b/f,gain_pp=100*(b-a)/f)
                totals[t][s,"p"]=b/f
                totals[t][s,"b"]=a/f
                if (t in BASE and s in BASE) or (t in decoders and s in (t,OLD)):
                    rules[s,"b"],rules[s,"p"]=values
            if rules:
                for c,batch in sampled.items():
                    batch[t]=resamples(root,ds,c,[cases[u][c] for u in universe],
                                        [cases[u][c] for u in pool],y,rules)
        for c,batch in sampled.items():
            contrasts_seen={name:[] for name in contrasts}
            for i in range(4000):
                values={m:next(gen)[3] for m,gen in batch.items()}
                for name in contrasts:
                    a,b,g=summarize(values,name)
                    matches(records[ds,name,c,str(i)],same_pp=a,other_pp=b,gap_pp=g)
                    if math.isfinite(g):
                        contrasts_seen[name].append(g)
            for gen in batch.values():
                assert next(gen,None) is None
            for name,samples in contrasts_seen.items():
                a,b,g=summarize(totals,name)
                matches(shifts[ds,name,c],same_pp=a,other_pp=b,gap_pp=g,
                        valid=len(samples),undefined=4000-len(samples),
                        low_pp=quantile(samples,.025),high_pp=quantile(samples,.975))
            print("Paired samples match",ds,c,flush=True)
    print("Verified",len(reference),"source/target cells including aggregate sources,",
          len(records),"draws and",len(shifts),"intervals.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path,nargs="?",default=Path("results"))
    parser.add_argument("--comparison",type=Path)
    parser.add_argument("--qwen-only",action="store_true")
    opts=parser.parse_args()
    verify(opts.results,opts.comparison or opts.results,("vl",) if opts.qwen_only else ("vl","smol"))

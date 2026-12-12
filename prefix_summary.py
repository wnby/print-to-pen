"""Check greedy choice prefixes against strict signed-logit decisions."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import write_table
from prefix_infer import QWEN, SMOL, original, read_choice, LIMIT
from project import write_rows
from vl_forecast import KEYS, COLLECTIONS, checked, checksum
from vl_summary import performance, source


def calls(root, model):
    """Combine one-token answers and the retained prefixes on replayed images."""
    raw = original(root,model)
    choices = QWEN if model=="vl" else SMOL
    replay = {}
    if model=="smol":
        meta = json.loads((root/"prefix_calls.json").read_bytes())
        file = root/"prefix_calls.csv.gz"
        assert meta["output_sha256"] == checksum(file)
        assert all(checksum(root/name)==h for name,h in meta["raw_sha256"].items())
        with gzip.open(file, "rt", encoding="utf8", newline="") as f:
            for row in csv.DictReader(f):
                k = row["uid"], row["view"], row["object_slot"]
                assert k in raw and k not in replay
                replay[k] = row
        pairs = {k[:2] for k,v in raw.items() if int(v["top_id"]) not in choices}
        assert set(replay)=={(*t,s) for t in pairs for s in ("A","B")}
    for k,r in raw.items():
        winner = int(r["top_id"])
        if k in replay:
            rec = replay[k]
            seq = json.loads(rec["token_ids"])
            texts = json.loads(rec["prefixes"])
            assert len(texts)==len(seq) and 1<=len(seq)<=LIMIT
            assert seq[0] == winner and not any(read_choice(s) for s in texts[:-1])
            answer = read_choice(texts[-1])
            assert answer==rec["choice"]
        else:
            seq = [winner]
            answer = read_choice(choices[winner])
        if winner in choices:
            assert len(seq)==1 and answer==choices[winner].strip()
        a,b = float(r["logit_a"]),float(r["logit_b"])
        yield dict(model=model,dataset=r["dataset"],uid=k[0],view=k[1],slot=k[2],
                   first_id=winner,length=len(seq),replayed=int(k in replay),
                   forced=("A" if a>b else "B" if b>a else ""),choice=answer)


def paired(cluster,sub,truth,names,series,intervals,draws):
    """Reuse the exact label counts and advance order within tied ranks."""
    dataset=names["dataset"]
    group=names["cluster"]
    labels,index=np.unique(sub[group],return_inverse=True)
    d=cluster[cluster.dataset.eq(dataset)&cluster.cluster.eq(group)]
    counts=np.array([np.fromstring(t,dtype=np.int32,sep=" ") for t in d.counts])
    assert np.array_equal(d.draw,np.arange(4000))
    assert counts.shape==(4000,len(labels)) and np.all(counts.sum(1)==len(labels))
    p,b = [performance(truth,sub["position_"+r].to_numpy(int),index,counts) for r in ("p","b")]
    assert np.array_equal(p[:,:3],b[:,:3])
    delta=p[:,4]-b[:,4]
    keep=np.isfinite(delta)
    lo,hi=np.quantile(delta[keep],[.025,.975]) if keep.any() else (np.nan,np.nan)
    intervals.append(dict(**names,estimate=series["recall_p"]-series["recall_b"],
                          low=lo,high=hi,undefined=int((~keep).sum()),valid=int(keep.sum())))
    for j,v in enumerate(delta):
        assert p[j,3].is_integer() and b[j,3].is_integer()
        draws.append(dict(**names,draw=j,n=int(p[j,0]),k=int(p[j,1]),failures=int(p[j,2]),
                          hits_p=int(p[j,3]),hits_b=int(b[j,3]),delta=format(v,".12g") if keep[j] else ""))


def analyze(root,out,models):
    order=pd.DataFrame(checked(root)).set_index("uid").sort_index()
    clusters=source(root,"cluster_counts.csv.gz")
    audit=source(root,"stability_scores.csv")
    answers,individual,lengths,scores,ci,draws=[],[],[],[],[],[]
    for model in models:
        records=list(calls(root,model))
        answers.extend(records)
        frame=pd.DataFrame(records)
        for dataset,n in COLLECTIONS.items():
            sub=order[order.dataset==dataset]
            data=frame[frame.dataset==dataset]
            k=(n+4)//5
            assert len(data)==4*n and len(sub)==n
            label=dict(model=model,dataset=dataset)
            for view in ("blank","hand"):
                d=data[data.view==view]
                assert len(d)==2*n
                known=d.choice.ne("")
                tied=d.forced.eq("")
                changed=known&~tied&d.choice.ne(d.forced)
                individual.append(dict(**label,view=view,n=len(d),first_choice=int((known&(d.length==1)).sum()),
                    extended=int((d.length>1).sum()),replayed=int(d.replayed.sum()),ties=int(tied.sum()),
                    resolved_ties=int((tied&known).sum()),changed_nonties=int(changed.sum()),
                    unresolved_ties=int((~known&tied).sum()),unresolved_nonties=int((~known&~tied).sum())))
                counts=Counter(zip(d.first_id,d.length))
                for (first_id,length),count in sorted(counts.items()):
                    lengths.append(dict(**label,view=view,first_id=int(first_id),length=int(length),count=count))
            data=data.set_index(["slot","view","uid"]).sort_index()
            failed,possible,old={},{},{}
            for slot,other in (("A","B"),("B","A")):
                b,h=[data.loc[slot,v].loc[sub.index] for v in ("blank","hand")]
                failed[slot]=((b.choice==slot)&(h.choice==other)).to_numpy()
                possible[slot]=((b.choice!=other)&(h.choice!=slot)).to_numpy()
                old[slot]=((b.forced==slot)&(h.forced==other)).to_numpy()
            for table in (failed,possible,old):
                table["strict"]=table["A"]&table["B"]
            for slot in ("A","B","strict"):
                y,ref=failed[slot],old[slot]
                assert (y<=possible[slot]).all()
                f=int(y.sum())
                record=dict(**label,slot=slot,n=n,k=k,failures=f,
                            possible=int(possible[slot].sum()),forced=int(ref.sum()),
                            gained=int((y&~ref).sum()),lost=int((~y&ref).sum()),uniform=k/n if f else np.nan)
                for rule in KEYS:
                    selected=sub["position_"+rule].to_numpy(int)<=k
                    assert selected.sum()==k
                    hits=int(y[selected].sum())
                    record["hits_"+rule]=hits
                    record["recall_"+rule]=hits/f if f else np.nan
                scores.append(record)
                if slot=="strict":
                    prior=audit[(audit.model==model)&(audit.dataset==dataset)]
                    assert len(prior)==1 and int(prior.iloc[0].failures)==record["forced"]
                    print(model,dataset,"strict forced",record["forced"],"greedy",f,"possible",record["possible"],
                          "hits",record["hits_p"],record["hits_b"],flush=True)
                    for group in ("word","object"):
                        paired(clusters,sub,y,dict(**label,cluster=group),record,ci,draws)
    out.mkdir(exist_ok=True,parents=True)
    for data,name in ((individual,"choices"),(lengths,"lengths"),(scores,"scores"),(ci,"intervals")):
        write_table(data,out/("prefix_"+name+".csv"))
    write_rows(answers,out/"prefix_outcomes.csv.gz")
    write_rows(draws,out/"prefix_draws.csv.gz")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=Path("results"))
    ap.add_argument("--qwen-only",action="store_true")
    ap.add_argument("--out",type=Path)
    opts=ap.parse_args()
    if opts.qwen_only and (not opts.out or opts.out.resolve()==opts.results.resolve()):
        ap.error("Use --out to keep a partial analysis separate")
    analyze(opts.results,opts.out or opts.results,("vl",) if opts.qwen_only else ("vl","smol"))

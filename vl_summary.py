"""Fixed forecasts for a decoder and a separate within-decoder comparison."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import write_table
from project import write_rows
from vl_forecast import checked, COLLECTIONS, KEYS


SLOTS = ("both","A","B")
VIEWS = ("blank","hand","print")
PAIRS = {"forecast": (("p","b"), ("h","p"), ("hand_flags","print_flags")),
         "within": (("p","b"), ("p","flag_blank"))}


def performance(truth, score, index, weights):
    """Compute R@20 in draws with changing n, exact ties and possible zero events."""
    perm = np.argsort(score, kind="stable")
    if not np.isfinite(score).all() or not len(score):
        raise ValueError("Expected nonempty finite scores")
    y, s, ids = truth[perm].astype(int), score[perm], index[perm]
    start = np.flatnonzero(np.r_[True, s[1:]!=s[:-1]])
    out = np.full((len(weights),5),np.nan)
    for i in range(0,len(weights),128):
        # Collapse equal scores, then select just the expected fraction of a boundary tie.
        counts = weights[i:i+128,ids]
        n = counts.sum(1)
        k = (n+4)//5
        block = np.add.reduceat(counts,start,axis=1)
        positive = np.add.reduceat(counts*y,start,axis=1)
        f = positive.sum(1)
        take = np.clip(k[:,None]-(block.cumsum(1)-block),0,block)
        h = (positive * take / np.maximum(1,block)).sum(1)
        r = np.divide(h,f,out=np.full(len(f),np.nan),where=f>0)
        out[i:i+len(f)] = np.stack([n,k,f,h,r],axis=1)
    return out


def orderings(frame, blank, printed, hand):
    """The archive ranking is already total. The within-model ranking uses fractional ties."""
    eligible = blank>0
    y = eligible & (hand<0)
    legacy = {key: frame["position_"+key].to_numpy(dtype=int) for key in KEYS}
    legacy["uniform"] = np.zeros(len(frame))
    # Encode the pair (no flag, blank margin) without assuming a bound on logits.
    _, rank = np.unique(blank, return_inverse=True)
    tiers = rank+(printed>=0)*len(blank)
    target = dict(b=blank, flag=(printed>=0).astype(int), flag_blank=tiers, p=printed)
    return y,dict(forecast=(np.ones(len(y),dtype=bool),legacy),within=(eligible,target))


def combine(forecast, records, available):
    record = records.reset_index(drop=True)
    if len(record)!=len(forecast)*len(available)*2:
        raise ValueError("Mismatch in image or prompt counts")
    numeric = record[["logit_a","logit_b","top_id","top_logit"]].to_numpy()
    if not np.isfinite(numeric).all() or (numeric[:,3]<numeric[:,:2].max(1)).any():
        raise ValueError("Invalid next-token logits")
    out = {}
    for view in available:
        q = record.loc[record.view.eq(view)].sort_values(["uid","object_slot"])
        a,b = [q[q.object_slot.eq(s)] for s in ("A","B")]
        for p in (a,b):
            if p.uid.tolist()!=forecast.uid.tolist() or not p.uid.is_unique:
                raise ValueError("Missing case, wrong dataset or duplicate response")
        x = (a.logit_a - a.logit_b).to_numpy(dtype=float)
        z = (b.logit_b - b.logit_a).to_numpy(dtype=float)
        out[view] = {"A":x, "B":z, "both":(x+z)/2}
    return out


def source(root,name):
    return pd.read_csv(root/name,keep_default_na=False,float_precision="round_trip")


def screen(root, prefix="vl"):
    """Measure the hits in the first phase without reading any complement or print query."""
    issued = source(root,prefix+"_screen.csv.gz")
    cases = pd.DataFrame(checked(root))
    output = []
    assert len(issued)==1732 and set(issued.phase)=={"screen"}
    for ds,n in COLLECTIONS.items():
        selection = cases[cases.dataset.eq(ds)&cases.selected.eq("1")].sort_values("uid")
        assert len(selection)==(n+4)//5
        margins = combine(selection,issued.loc[issued.dataset.eq(ds)],("blank","hand"))
        for slot in SLOTS:
            valid = margins["blank"][slot]>0
            hits = (valid & (margins["hand"][slot]<0)).sum()
            output.append(dict(dataset=ds,slot=slot,checked=len(valid),prompts=len(valid)*4 if slot=="both"
                               else len(valid)*2,correct_blank=valid.sum(),hits=hits,precision=hits/len(valid)))
    return output


def spelling_check(sub,logs,primary):
    """Change only the two token columns read from each stored forward pass."""
    ds = sub["dataset"].iloc[0]
    selected = sub.selected.eq("1").to_numpy()
    alt = logs.copy()
    alt["logit_a"], alt["logit_b"] = logs.bare_a, logs.bare_b
    bare = combine(sub,alt,VIEWS)
    def event(x):
        return (x["blank"]["both"]>0) & (x["hand"]["both"]<0)
    first,second = event(primary),event(bare)
    changed = (first!=second).sum()
    out = []
    for variant,hits,options in (("space",first,(330,389)),("bare",second,(49,50))):
        found = (hits & selected).sum()
        if not hits.sum():
            raise ValueError("Recall undefined for empty failure set")
        out.append(dict(dataset=ds,tokens=variant,n=len(sub),k=int(selected.sum()),hits=found,
                        failures=hits.sum(),recall=found/hits.sum(),changed=changed,
                        prompts=len(logs),ab_top=logs.top_id.isin(options).sum()))
    return out


def summarize(root, prefix="vl"):
    upfront = screen(root,prefix)
    cases = pd.DataFrame(checked(root))
    raw = pd.concat([source(root,prefix+"_screen.csv.gz"),source(root,prefix+"_remainder.csv.gz")],ignore_index=True)
    assert len(raw)==12972 and set(raw.dataset)==set(COLLECTIONS)
    counts = source(root,"cluster_counts.csv.gz")
    quality,stats,ci,replicates,by_case = [],[],[],[],[]
    spelling = []
    choices = [32,33] if prefix=="vl" else [330,389]
    for ds,total in COLLECTIONS.items():
        sub = cases[cases.dataset.eq(ds)].sort_values("uid")
        logs = raw.loc[raw.dataset.eq(ds)]
        margins = combine(sub,logs,VIEWS)
        if prefix=="smol":
            spelling.extend(spelling_check(sub,logs,margins))
        for view in VIEWS:
            parts = logs.loc[logs.view.eq(view)]
            x,z,u = (margins[view][v] for v in ("A","B","both"))
            quality.append(dict(dataset=ds,view=view,n=total,correct=(u>0).sum(),negative=(u<0).sum(),
                      zero=(u==0).sum(),a_zero=(x==0).sum(),b_zero=(z==0).sum(),
                      opposite=(x*z<0).sum(),different=(np.sign(x)!=np.sign(z)).sum(),
                      prompts=len(parts),ab_top=parts.top_id.isin(choices).sum(),
                      a_correct=(x>0).sum(),b_correct=(z>0).sum()))
        for i,row in enumerate(sub.itertuples()):
            record = dict(dataset=ds,uid=row.uid,selected=int(row.selected))
            for view in VIEWS:
                for slot in SLOTS:
                    record[view+"_"+slot] = margins[view][slot][i]
            by_case.append(record)
        designs = {}
        for slot in SLOTS:
            y,design = orderings(sub,margins["blank"][slot],margins["print"][slot],margins["hand"][slot])
            for domain,(keep,seq) in design.items():
                if slot=="both":
                    designs[domain]=(keep,y[keep],seq)
                for name,ranking in seq.items():
                    n,k,f,h,r = performance(y[keep],ranking[keep],np.zeros(keep.sum(),dtype=int),
                                             np.ones((1,1),dtype=int))[0]
                    assert int(f)>0 and int(f)==int(y.sum())
                    stats.append(dict(dataset=ds,scope=domain,slot=slot,rule=name,n=int(n),k=int(k),
                                 failures=int(f),hits=h,recall=r,precision=h/k))
                    if domain=="forecast" and name=="p":
                        first, = [x for x in upfront if x["dataset"]==ds and x["slot"]==slot]
                        assert first["hits"]==h and first["checked"]==k
        for group in ("word","object"):
            classes,idx = np.unique(sub[group],return_inverse=True)
            selected = counts[counts.dataset.eq(ds)&counts.cluster.eq(group)]
            assert np.array_equal(selected.draw,np.arange(4000))
            w = np.array([np.fromstring(t,dtype=np.int32,sep=" ") for t in selected.counts])
            assert w.shape==(4000,len(classes)) and (w.sum(1)==len(classes)).all() and w.min()>=0
            w = np.vstack([np.ones((1,len(classes)),dtype=np.int32),w])
            for domain,(keep,y,rules) in designs.items():
                needed = sorted({s for pair in PAIRS[domain] for s in pair})
                estimates = {s:performance(y,rules[s][keep],idx[keep],w) for s in needed}
                base = estimates["p"]
                diff = {}
                for test,control in PAIRS[domain]:
                    name = test+"-"+control
                    series = estimates[test][:,-1]-estimates[control][:,-1]
                    diff[name] = series
                    ok = np.isfinite(series[1:])
                    if not ok.any():
                        raise ValueError("No valid resampled recalls")
                    lo,hi = np.quantile(series[1:][ok],[.025,.975])
                    ci.append(dict(dataset=ds,scope=domain,cluster=group,test=test,control=control,
                             estimate=series[0],low=lo,high=hi,valid=ok.sum(),undefined=(~ok).sum()))
                for j in range(1,len(w)):
                    row = dict(dataset=ds,scope=domain,cluster=group,draw=j-1,
                               n=int(base[j,0]),k=int(base[j,1]),failures=int(base[j,2]))
                    for name in ("p-b","h-p","hand_flags-print_flags","p-flag_blank"):
                        row[name] = format(diff[name][j],".12g") if name in diff and np.isfinite(diff[name][j]) else ""
                    replicates.append(row)
    for name,items in (("quality",quality),("scores",stats),("intervals",ci)):
        write_table(items,root/(prefix+"_"+name+".csv"))
    if prefix=="smol":
        write_table(spelling,root/"smol_tokens.csv")
    write_rows(replicates,root/(prefix+"_draws.csv.gz"))
    write_rows(by_case,root/(prefix+"_margins.csv.gz"))
    print(pd.DataFrame([s for s in stats if s["slot"]=="both"]).to_string(index=False))
    print(pd.DataFrame(ci).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=Path("results"))
    ap.add_argument("--screen-only",action="store_true")
    ap.add_argument("--smol",action="store_true",help="Rebuild the separate SmolVLM replication")
    args=ap.parse_args()
    prefix="smol" if args.smol else "vl"
    screen_rows=screen(args.results,prefix)
    write_table(screen_rows,args.results/(prefix+"_screen_yield.csv"))
    if args.screen_only:
        print(pd.DataFrame(screen_rows).to_string(index=False))
    else:
        summarize(args.results,prefix)

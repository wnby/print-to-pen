"""Compare score providers on exactly the same target cases. See workflow/score_source.md."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import write_table
from project import write_rows
from vl_forecast import checked, COLLECTIONS, MODELS
from vl_summary import performance, source


ENCODERS = MODELS + ("rn50", "dc32", "meta16", "conv")
DECODERS = ("vl", "smol")
HISTORY = "historical_ranks"


def inputs(root, decoders):
    ref = pd.DataFrame(checked(root)).sort_values(["dataset", "uid"])
    assert ref.uid.is_unique
    scores = {}
    for key in ENCODERS + decoders:
        target = key in decoders
        raw = source(root, (key+"_margins" if target else "grid_"+key)+".csv.gz")
        assert raw.uid.is_unique and set(raw.uid) == set(ref.uid)
        raw = raw.set_index("uid").loc[ref.uid]
        assert np.array_equal(raw.dataset, ref.dataset)
        if target:
            raw = raw.rename(columns={"blank_both":"b", "print_both":"p", "hand_both":"h"})
        else:
            assert (raw.model == key).all()
            for field in ("object","word"):
                assert np.array_equal(raw[field], ref[field])
        scores[key] = raw[["b","p","h"]].to_numpy(float)
        assert np.isfinite(scores[key]).all()
    scores[HISTORY] = ref[["position_b", "position_p"]].to_numpy(int)
    return ref, scores


def links(root, decoders):
    """Each diagonal must recover the earlier analysis."""
    reference = {}
    ref = source(root,"ranking.csv")
    ref = ref[(ref.prompt=="ensemble") & (ref["sample"]=="own")]
    for r in ref.itertuples():
        if r.method in ("blank","print"):
            reference[r.dataset,r.model,r.method] = r.recall
    for key in decoders:
        for r in source(root,key+"_scores.csv").itertuples():
            if r.scope=="within" and r.slot=="both" and r.rule in ("b","p"):
                reference[r.dataset,key,{"b":"blank","p":"print"}[r.rule]] = r.recall
    assert len(reference) == (len(MODELS)+len(decoders))*4
    return reference


def evaluate(scores, provider, target, index, weights):
    # The source's own eligibility and handwriting never enter the selection.
    b, _, h = scores[target].T
    keep = b > 0
    y = h[keep] < 0
    a, p = [performance(y, scores[provider][keep,i], index[keep], weights) for i in (0,1)]
    assert np.array_equal(a[:,:3], p[:,:3])
    return a, p, 100*(p[:,4]-a[:,4])


def contrasts(scores, reference, decoders, clusters, ds):
    # Row zero gives the unresampled estimate. The following rows keep the
    # original paired word or object multiplicities in the recorded order.
    summaries, draws = [], []
    for label in ("word","object"):
        classes, index = np.unique(reference[label], return_inverse=True)
        samples = clusters[(clusters.dataset==ds) & (clusters.cluster==label)]
        assert np.array_equal(samples.draw, np.arange(4000))
        w = np.array([np.fromstring(s, dtype=np.int32, sep=" ") for s in samples.counts])
        assert w.shape == (4000,len(classes)) and (w.sum(1)==len(classes)).all() and w.min()>=0
        w = np.vstack((np.ones((1,len(classes)), dtype=np.int32),w))
        for group in ("initial",)+decoders:
            same, other = [], []
            targets = MODELS if group=="initial" else [group]
            for t in targets:
                for s in (MODELS if group=="initial" else (t,HISTORY)):
                    _, _, g = evaluate(scores,s,t,index,w)
                    (same if s==t else other).append(g)
            assert (len(same),len(other)) == ((6,30) if group=="initial" else (1,1))
            a, b = [np.mean(x,axis=0) for x in (same,other)]
            diff = a-b
            good = np.isfinite(diff[1:])
            assert np.isfinite(diff[0]) and good.any()
            lo, hi = np.quantile(diff[1:][good], [.025,.975])
            tag = dict(dataset=ds,cluster=label,target=group)
            summaries.append(dict(**tag,same_pp=a[0],other_pp=b[0],gap_pp=diff[0],
                                  low_pp=lo,high_pp=hi,valid=good.sum(),undefined=(~good).sum()))
            for i in range(1,len(w)):
                def fmt(v):
                    return format(v[i],".12g") if np.isfinite(v[i]) else ""
                draws.append(dict(**tag,draw=i-1,same_pp=fmt(a),other_pp=fmt(b),gap_pp=fmt(diff)))
            print(ds,label,group,"paired gap",round(diff[0],3),flush=True)
    return summaries, draws


def run(root, out, decoders):
    ref, bank = inputs(root,decoders)
    expected = links(root,decoders)
    weights = source(root,"cluster_counts.csv.gz")
    rows, totals, samples = [], [], []
    for ds,n in COLLECTIONS.items():
        keep = ref.dataset.eq(ds).to_numpy()
        assert keep.sum() == n
        scores = {m:a[keep] for m,a in bank.items()}
        for t in ENCODERS + decoders:
            sources = ENCODERS + decoders + ((HISTORY,) if t in decoders else ())
            for s in sources:
                a,b,g = evaluate(scores,s,t,np.zeros(n,dtype=int),np.ones((1,1),dtype=int))
                assert np.isfinite(g[0])
                u,k,f,x,brec = a[0]
                y,prec = b[0,3:]
                if s==t and (t in MODELS or t in decoders):
                    assert abs(expected[ds,t,"blank"]-brec)<1e-10
                    assert abs(expected[ds,t,"print"]-prec)<1e-10
                rows.append(dict(dataset=ds,target=t,source=s,n=int(u),k=int(k),failures=int(f),
                                 blank_hits=x,print_hits=y,blank_recall=brec,print_recall=prec,gain_pp=g[0]))
        a,b = contrasts(scores,ref[keep],decoders,weights,ds)
        totals.extend(a)
        samples.extend(b)
    out.mkdir(exist_ok=True,parents=True)
    write_table(rows,out/"score_source.csv")
    write_table(totals,out/"score_source_intervals.csv")
    write_rows(samples,out/"score_source_draws.csv.gz")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("results"))
    parser.add_argument("--out",type=Path)
    parser.add_argument("--qwen-only",action="store_true",help="Check the first decoder in a separate directory")
    args=parser.parse_args()
    if args.qwen_only and (not args.out or args.results.resolve()==args.out.resolve()):
        parser.error("Choose a separate --out for a partial check")
    run(args.results, args.out or args.results, ("vl",) if args.qwen_only else DECODERS)

"""Recompute the expanded candidate and fixed-card experiments from public scores."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyze import load_ledgers, write_table
from bootstrap import weighted_performance, SEED
from metrics import evaluate
from paired_data import DATASETS, MODELS


def check_ledger(frame, ref):
    rows = frame.sort_values("uid").reset_index(drop=True)
    for col in ("uid","object","word"):
        assert rows[col].equals(ref[col])
    return rows


def vocab_data(path, src, ds, model, ref, sample):
    frame = check_ledger(src[src.dataset.eq(ds) & src.model.eq(model)],ref)
    assert frame.classes.eq(len(set(ref.object).union(ref.word))).all()
    correct = frame.blank_label.eq(frame.object)
    keep = correct.to_numpy() if sample=="verified" else np.ones(len(frame),dtype=bool)
    d = frame[keep]
    y = d.blank_label.eq(d.object) & d.hand_label.ne(d.object)
    change = d.print_label.ne(d.blank_label)
    assert d.anchor.lt(0).equals(change)
    assert (d.blank_gap>0).all() and (d.print_gap>0).all()
    info = dict(blank_correct=int(correct.sum()), hand_to_word=int((y & d.hand_label.eq(d.word)).sum()),
                classes=int(frame.classes.iloc[0]))
    scores = dict(blank=d.blank_gap.to_numpy(), anchored=d.anchor.to_numpy(),
                  print_gap=d.print_gap.to_numpy(), change=(~change).to_numpy(dtype=int))
    return keep, y.to_numpy(), scores, info


def card_data(path, src, ds, model, ref, sample):
    all_cards = pd.read_csv(path/("card_"+model+".csv.gz"),float_precision="round_trip",keep_default_na=False)
    assert all_cards.model.eq(model).all() and len(all_cards)==sum(DATASETS.values())
    assert all_cards.groupby("word").patch_sha256.nunique().max()==1
    frame = check_ledger(all_cards[all_cards.dataset.eq(ds)],ref)
    keep = ref.b.to_numpy()>0
    y = ref.h.to_numpy()[keep]<0
    scores = {k:frame[k].to_numpy()[keep] for k in ("empty","mirrored","card")}
    scores.update(blank=ref.b.to_numpy()[keep],matched=ref.p.to_numpy()[keep])
    return keep,y,scores,{}


def run(path, design, draws=4000):
    primary = load_ledgers(path)
    if design == "vocabulary":
        method = vocab_data
        src = pd.read_csv(path/"vocabulary.csv.gz", float_precision="round_trip",keep_default_na=False)
        assert len(src)==sum(DATASETS.values())*len(MODELS)
        samples = ["all","verified"]
        target, baselines = "anchored", ["blank","change","print_gap"]
    else:
        method = card_data
        samples, src = ["own"], None
        target, baselines = "card", ["blank","empty","mirrored","matched"]
    rows, intervals = [], []
    for j, (ds, models) in enumerate(primary.items()):
        for sample in samples:
            inputs = {}
            for model, ref in models.items():
                info = method(path,src,ds,model,ref,sample)
                inputs[model] = info
                keep,y,scores,extra = info
                for key,score in scores.items():
                    counts = {}
                    if design=="card":
                        pred = score < 0
                        counts = dict(flags=pred.sum(),false_alarms=np.sum(pred & ~y),
                                      missed=np.sum(~pred & y),
                                      flips_from_matched=np.sum(pred != (scores["matched"]<0)))
                    rows.append(dict(dataset=ds,model=model,sample=sample,method=key,
                                     **extra,**counts,**evaluate(y,score)))
            base = next(iter(models.values()))
            for a,group in enumerate(["word","object"]):
                labels,ids = np.unique(base[group],return_inverse=True)
                n = len(labels)
                rng = np.random.default_rng(SEED+100*j+a)
                weights = rng.multinomial(n,np.ones(n)/n,size=draws).astype(np.int32)
                weights = np.vstack([np.ones((1,n),dtype=np.int32),weights])
                results = {}
                for model,(keep,y,scores,_) in inputs.items():
                    block = {}
                    for name,score in scores.items():
                        v = weighted_performance(y,score,ids[keep],weights)
                        expected = evaluate(y,score)
                        np.testing.assert_allclose(v[0],[expected["recall"],expected["auroc"]],atol=1e-10)
                        block[name]=v
                    results[model]=block
                macro={key:np.mean([b[key] for b in results.values()],axis=0) for key in scores}
                for model, block in dict(**results,macro=macro).items():
                    for b in baselines:
                        effect=block[target]-block[b]
                        low,high=np.quantile(effect[1:],[.025,.975],axis=0)
                        for k,metric in enumerate(("recall","auroc")):
                            intervals.append(dict(dataset=ds,model=model,sample=sample,cluster=group,
                                draws=draws,comparison=target+"-"+b,metric=metric,estimate=effect[0,k],
                                low=low[k],high=high[k]))
                print(ds,sample,group,"complete",flush=True)
    write_table(rows,path/(design+"_scores.csv"))
    write_table(intervals,path/(design+"_intervals.csv"))
    print(pd.DataFrame(rows).groupby(["dataset","sample","method"]).recall.mean().unstack().round(4))
    print(pd.DataFrame(intervals).query('model=="macro" and cluster=="word" and metric=="recall"')[
        ["dataset","sample","comparison","estimate","low","high"]].round(4).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--only",choices=("vocabulary","card"))
    args=p.parse_args()
    for name in ([args.only] if args.only else ["vocabulary","card"]):
        run(args.results,name)

"""Analyze paired wall times and held-back outcomes. Uses no model calls."""
import argparse
from pathlib import Path
import statistics
from collections import defaultdict
from verify_search import DATA, records
import csv


def write(path, data):
    with path.open("w",newline="",encoding="utf8") as file:
        w = csv.DictWriter(file,fieldnames=list(data[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def run(root):
    outcomes = defaultdict(dict)
    for row in records(root,"timing_outcomes.csv.gz"):
        if float(row["b"]) > 0:
            outcomes[row["dataset"]][row["uid"]] = float(row["h"]) < 0
    weights = defaultdict(dict)
    for row in records(root,"timing_weights.csv.gz"):
        group = row["dataset"], int(row["trial"]), row["method"]
        assert row["uid"] not in weights[group]
        weights[group][row["uid"]] = float(row["prob"])
    by = {}
    for trial in records(root,"timing_runs.csv"):
        ds = trial["dataset"]
        tag = ds, int(trial["trial"]), trial["method"]
        y, p = outcomes[ds], weights[tag]
        assert y.keys()==p.keys() and abs(sum(p.values())-int(trial["k"]))<1.e-7
        hits = sum(p[i] for i in p if y[i])
        assert tag not in by
        by[tag] = dict(seconds=int(trial["elapsed_ns"])/1e9,first=int(trial["first"]),
                       rounds=int(trial["rounds"]),calls=int(trial["calls"]),
                       batches=int(trial["batches"]),per_case=int(trial["calls"])/len(y),
                       hits=hits,recall=hits/sum(y.values()))
    assert len(by)==len(weights)==52
    pairs, summaries = [], []
    for ds,y in outcomes.items():
        pool = []
        for t in range(12):
            a,b=(by[ds,t,key] for key in ("full","sample"))
            item=dict(dataset=ds,trial=t,n=len(y),failures=sum(y.values()),k=(len(y)+4)//5)
            for method,run in (("full",a),("sample",b)):
                item.update({method+"_"+name:v for name,v in run.items()})
            pool.append(dict(**item,ratio=b["seconds"]/a["seconds"],
                             sample_faster=int(b["seconds"]<a["seconds"]),
                             abs_gap=abs(b["recall"]-a["recall"])))
        pairs.extend(pool)
        desc = dict(dataset=ds,n=len(y),failures=sum(y.values()),k=(len(y)+4)//5)
        for field in ("full_seconds","sample_seconds","ratio"):
            desc["median_"+field] = statistics.median(r[field] for r in pool)
        for field in ("full_recall","sample_recall","abs_gap","full_per_case","sample_per_case",
                      "full_rounds","sample_rounds","full_batches","sample_batches"):
            desc["mean_"+field] = statistics.mean(r[field] for r in pool)
        desc["faster"] = sum(r["sample_faster"] for r in pool)
        desc["n_pairs"] = len(pool)
        desc["aggregate_ratio"] = (sum(r["sample_seconds"] for r in pool) /
                                   sum(r["full_seconds"] for r in pool))
        summaries.append(desc)
        print({k:round(v,5) if isinstance(v,float) else v for k,v in desc.items()})
    assert set(outcomes)==set(DATA)
    write(root/"timing_pairs.csv",pairs)
    write(root/"timing_summary.csv",summaries)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("results"))
    run(parser.parse_args().results)

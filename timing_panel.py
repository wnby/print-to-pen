"""Assemble the live panel and compare logged signs with the dense replay.

No timing measurement is estimated from the dense files. The comparison is made
only after inference has ended. Use --verify to check an existing release.
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

from timing_summary import run, write
from verify_search import MODELS, DATA, records
from verify_timing import check

HERE = Path(__file__).resolve().parent
SERIES = (*MODELS,"meta32","recomputed")


def detail(folder, source, key, draw_check=True):
    cfg = json.loads((folder/"timing_config.json").read_text(encoding="utf8"))
    model = key if key in MODELS else "meta32"
    assert cfg["checkpoint"] == model and ("rank_cache" in cfg) == (key=="recomputed")
    file = "inputs" if model in MODELS[:6] else ("holdout_inputs" if model in MODELS else "timing_inputs")
    assert cfg["revision"]==json.loads((HERE/(file+".json")).read_bytes())[model]["revision"]
    if model in MODELS:
        grid = {(r["dataset"],r["uid"]):r for r in records(source,"grid_"+model+".csv.gz")}
        assert len(grid) == sum(DATA.values()) and all(g["model"]==model for g in grid.values())
    else:
        grid = {}
    n = defaultdict(int)
    maximum = {ds:0.0 for ds in DATA}
    first = defaultdict(list)
    for r in records(folder,"timing_outcomes.csv.gz"):
        ds = r["dataset"]
        idx = ds, r["uid"]
        if grid:
            old = grid[idx]
            assert (r["object"],r["word"])==(old["object"],old["word"])
            for field in ("b","h"):
                a,b = float(r[field]),float(old[field])
                n[ds,"endpoint"] += 1
                n[ds,"endpoint_diff"] += (a<0)!=(b<0)
                maximum[ds] = max(maximum[ds],abs(a-b))
        if float(r["b"])>0:
            first[ds].append(r["uid"])
    observed = defaultdict(list)
    for r in records(folder,"timing_decisions.csv.gz"):
        ds, t, j = r["dataset"],int(r["trial"]),int(r["level"])
        n[ds,"decisions"] += 1
        n[ds,"measured"] += int(t>=0)
        if r["method"]=="sample" and int(r["step"])==0:
            assert j==32
            observed[ds,t].append(r["uid"])
        if grid:
            a = float(r["margin"])
            b = float(grid[ds,r["uid"]]["p" if j==32 else f"g{j:02d}"])
            n[ds,"query_diff"] += (a<0)!=(b<0)
            maximum[ds] = max(maximum[ds],abs(a-b))
    if draw_check:
        import numpy as np
        for d,ds in enumerate(DATA):
            for t in range(-1,12):
                rng = np.random.default_rng(341000 + 100*d + t)
                indices = rng.choice(len(first[ds]),32,replace=False)
                assert observed[ds,t] == [first[ds][i] for i in indices], (key,ds,t)
    return {ds:dict(total_queries=n[ds,"decisions"],measured_queries=n[ds,"measured"],
                    dense_endpoint_checks=n[ds,"endpoint"],dense_query_checks=n[ds,"decisions"] if grid else 0,
                    endpoint_mismatches=n[ds,"endpoint_diff"] if grid else "",
                    query_mismatches=n[ds,"query_diff"] if grid else "",
                    max_abs_margin_drift=maximum[ds] if grid else "") for ds in DATA}


def compare_repeat(source, folder):
    for filename,fields in [("timing_outcomes.csv.gz",("b","h")),
                            ("timing_decisions.csv.gz",("margin",)),
                            ("timing_weights.csv.gz",("prob",))]:
        original=list(records(source,filename))
        changed=list(records(folder,filename))
        assert len(original)==len(changed)
        for a,b in zip(original,changed):
            for k in fields:
                if k=="prob":
                    assert a.pop(k)==b.pop(k)
                else:
                    assert (float(a.pop(k))<0)==(float(b.pop(k))<0)
            assert a==b, (filename,a,b)


def assemble(root, verify=False):
    by_pool, by_pair = [], []
    for key in SERIES:
        folder = root if key=="meta32" else root/"timing"/key
        if not verify:
            run(folder)
        panel = "main" if key in MODELS[:6] else ("extra" if key in MODELS else "separate")
        meta = dict(panel=panel,model="meta32" if panel=="separate" else key,
                    rank="recomputed" if key=="recomputed" else "cached")
        if verify:
            check(folder,root)
        # The standard-library check uses the saved sampled indices. A full
        # replay additionally regenerates NumPy PCG64 draws from every seed.
        audit = detail(folder,root,key,draw_check=not verify)
        if key=="recomputed":
            compare_repeat(root,folder)
        for row in records(folder,"timing_summary.csv"):
            by_pool.append({**meta,**row,**audit[row["dataset"]]})
        for row in records(folder,"timing_pairs.csv"):
            by_pair.append({**meta,**row})
    for path,rows in [("timing_pools.csv",by_pool),("timing_trials.csv",by_pair)]:
        if verify:
            assert list(records(root,path))==[{k:str(v) for k,v in r.items()} for r in rows],path
        else:
            write(root/path,rows)
    assert len(by_pool)==22 and len(by_pair)==264
    for panel in ("main","extra","separate"):
        series=[r for r in by_pool if r["panel"]==panel and r["rank"]=="cached"]
        print(panel, sum(float(r["median_ratio"])<1.0 for r in series), "of",
              len(series),"pools with a median paired time ratio below one.")
    print("Queries including warm-ups",sum(r["total_queries"] for r in by_pool))
    print("Dense comparisons",sum(r["dense_endpoint_checks"]+r["dense_query_checks"] for r in by_pool),
          "mismatches",sum(r["endpoint_mismatches"]+r["query_mismatches"]
                           for r in by_pool if r["dense_query_checks"]))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--verify",action="store_true")
    opts=p.parse_args()
    assemble(opts.results,opts.verify)

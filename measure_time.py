"""Separate paired timing check. Run on CUDA according to workflow/timing.md."""
import argparse
import csv
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
import transformers

import fetch
from dense import prepare as prepare_encoder, OPENCLIP
from live_check import pairs_without_hand
from metrics import budget
from opacity import select
from paired_data import DATASETS, load, rgb
from project import write_rows
from split_search import pilot_rank, select_split

KEY = "meta32"
LOCK = json.loads(Path(__file__).with_name("timing_inputs.json").read_bytes())
BATCH = 32
N_PAIRS = 12


def save(records, file):
    with file.open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def prepare(rows, proc, role):
    out = torch.empty((len(rows),3,224,224),dtype=torch.float32,device="cuda")
    for i in range(0,len(rows),BATCH):
        items = [rgb(row,role) for row in rows[i:i+BATCH]]
        out[i:i+len(items)].copy_(proc(items))
    return out


def compare(model, tensors, text):
    v = model(tensors)
    vectors = v.cpu().numpy().astype(np.float64)
    margins = np.einsum("ij,ij->i",vectors,text)
    assert np.isfinite(margins).all()
    return margins


def endpoint(model, images, text):
    return np.concatenate([compare(model,images[i:i+BATCH],text[i:i+BATCH])
                           for i in range(0,len(images),BATCH)])


def run_dataset(ds, rows, proc, model, diff, recompute_rank=False):
    """Accept only the edited pair. No manual outcomes are loaded or scored here."""
    print("Preprocessing", ds, flush=True)
    assert not any("hand" in r for r in rows)
    blank, printed = (prepare(rows,proc,role) for role in ("blank","print"))
    b = endpoint(model,blank,diff)
    valid = np.flatnonzero(b>0)
    n = len(valid)
    k = budget(n,20)
    dataset_index = list(DATASETS).index(ds)
    stats, queries, chances = [], [], []
    print("Eligible",ds,n,"quota",k,flush=True)
    for trial in range(-1,N_PAIRS):
        order = ("full","sample") if (trial+dataset_index)%2==0 else ("sample","full")
        for place,method in enumerate(order):
            calls = []

            def ask(indices,j):
                ix = valid[indices]
                answer = []
                for start in range(0,len(ix),BATCH):
                    sub = ix[start:start+BATCH]
                    sel = torch.as_tensor(sub,device="cuda",dtype=torch.long)
                    if j == 32:
                        images = printed.index_select(0,sel)
                    else:
                        t = j/32.
                        images = ((1-t)*blank.index_select(0,sel) +
                                  t*printed.index_select(0,sel))
                    answer.append(compare(model,images,diff[sub]))
                m = np.concatenate(answer)
                calls.append((ix,j,m))
                return m < 0

            seed = 341000 + 100*dataset_index + trial
            ids = None
            if method == "sample" and recompute_rank:
                pilot_rank.cache_clear()
            torch.cuda.synchronize()
            before = time.perf_counter_ns()
            if method=="full":
                weights, count, trace = select(n,k,ask)
                first, rounds, rank = 32, len(trace), 0
            else:
                ids = np.random.default_rng(seed).choice(n,32,replace=False)
                rank,_ = pilot_rank(n,k,32)
                weights, detail = select_split(n,k,ask,ids=ids,rank=rank)
                first, rounds, count = detail["first"], detail["rounds"], detail["calls"]
            torch.cuda.synchronize()
            elapsed = time.perf_counter_ns()-before
            if method == "sample" and recompute_rank:
                state = pilot_rank.cache_info()
                assert state.misses == 1 and state.hits == 0
            assert rounds==len(calls) and count==sum(len(c[0]) for c in calls)
            assert all((c[2] != 0).all() for c in calls)
            meta = dict(dataset=ds,trial=trial,method=method)
            print(ds,trial,method,count,rounds,"%.3f s"%(elapsed/1e9),flush=True)
            stats.append(dict(**meta,position=place+1,elapsed_ns=elapsed,n=n,k=k,
                              calls=count,first=first,rounds=rounds,batches=sum(
                              (len(c[0])+BATCH-1)//BATCH for c in calls),rank=rank,
                              seed=seed if ids is not None else "",
                              members=" ".join(map(str,sorted(ids))) if ids is not None else ""))
            for step,(ix,j,m) in enumerate(calls):
                queries.extend(dict(**meta,step=step,uid=rows[i]["uid"],level=j,margin=val)
                               for i,val in zip(ix,m))
            chances.extend(dict(**meta,uid=rows[i]["uid"],prob=prob) for i,prob in zip(valid,weights))
    return b,stats,queries,chances


@torch.inference_mode()
def run(args, key=KEY):
    assert torch.cuda.is_available() and torch.cuda.device_count()>=1
    torch.manual_seed(1701)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    fetch.LOCK.update(LOCK)
    if key == KEY:
        for file in LOCK[key]["files"]:
            fetch.download((key,file,args.cache,args.endpoint))
    paired={ds:pairs_without_hand(args.cache,ds) for ds in DATASETS}
    labels=sorted({row[field] for rows in paired.values() for row in rows for field in ("object","word")})
    args.device = "cuda"
    model,proc,text = prepare_encoder(args,key,labels,fresh_text=True)
    vec = dict(zip(labels,text.astype(np.float64)))
    args.results.mkdir(exist_ok=True,parents=True)
    config=dict(checkpoint=key,revision=fetch.LOCK[key]["revision"],python=platform.python_version(),
                os=platform.system(),torch=torch.__version__,cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(0),
                numpy=np.__version__,transformers=transformers.__version__,max_batch=BATCH,
                precision="FP32", timer="perf_counter_ns",warmup_pairs=1,measured_pairs=N_PAIRS)
    if key in OPENCLIP:
        import open_clip
        config["open_clip"] = open_clip.__version__
    recompute_rank = getattr(args,"recompute_rank",False)
    if recompute_rank:
        config["rank_cache"] = "clear before each timed sample, one verified miss"
    (args.results/"timing_config.json").write_bytes((json.dumps(config,indent=2)+"\n").encode())
    diffs, blank = {},{}
    rows, calls, weights = [], [], []
    for ds,cases in paired.items():
        diffs[ds] = np.stack([vec[r["object"]]-vec[r["word"]] for r in cases])
        blank[ds], stats, transcript, decisions = run_dataset(ds,cases,proc,model,diffs[ds],recompute_rank)
        rows.extend(stats)
        calls.extend(transcript)
        weights.extend(decisions)
        torch.cuda.empty_cache()
    save(rows,args.results/"timing_runs.csv")
    write_rows(calls,args.results/"timing_decisions.csv.gz")
    write_rows(weights,args.results/"timing_weights.csv.gz")
    print("All selections saved before outcome inference.",flush=True)
    outcomes=[]
    for ds in DATASETS:
        data = load(args.cache,ds)
        assert [r["uid"] for r in data] == [r["uid"] for r in paired[ds]]
        hand = endpoint(model,prepare(data,proc,"hand"),diffs[ds])
        assert (hand!=0).all() and (blank[ds]!=0).all()
        outcomes.extend(dict(dataset=ds,uid=r["uid"],object=r["object"],word=r["word"],b=b,h=h)
                        for r,b,h in zip(data,blank[ds],hand))
    write_rows(outcomes,args.results/"timing_outcomes.csv.gz")
    print("Held-back outcomes recorded.",len(outcomes),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=Path("cache"))
    parser.add_argument("--results",type=Path,default=Path("results"))
    parser.add_argument("--endpoint",default="https://huggingface.co")
    parser.add_argument("--recompute-rank",action="store_true",
                        help="Repeat the MetaCLIP B/32 trial in timing/recomputed with a fresh rank.")
    args = parser.parse_args()
    if args.recompute_rank:
        args.results = args.results / "timing" / "recomputed"
    if (args.results / "timing_outcomes.csv.gz").exists():
        raise FileExistsError("Completed run. Choose another results folder.")
    run(args)

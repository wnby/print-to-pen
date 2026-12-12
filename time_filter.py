"""On-demand paired Search and Filter measurements. See workflow/filter_timing.md."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
from pathlib import Path
import platform
import time

import numpy as np
import open_clip
import timm
import torch
import transformers

import confirmation as conv
import dense
import fetch
from exact import filter_exact
from live_check import pairs_without_hand
from measure_panel_time import ORDER
from measure_time import BATCH, prepare, compare, endpoint, save
from metrics import budget
from opacity import select
from paired_data import DATASETS
from project import write_rows
from split_search import pilot_rank

PANEL = ORDER + ("conv",)
TRIALS = 12


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def fingerprint(file):
    return sha256(Path(__file__).with_name(file).read_bytes()).hexdigest()


def encoders(args, key, labels):
    if key == conv.NAME:
        fetch.LOCK.update(conv.LOCK)
        for name in conv.LOCK[key]["files"]:
            fetch.download((key, name, args.cache, args.endpoint))
        model, prep = conv.load_checkpoint(args.cache)
        model = model.to("cuda")
        vectors = conv.load_text(args.cache, model, labels)
        return lambda x: model.encode_image(x, normalize=True), prep, vectors
    run, prep, text = dense.prepare(args, key, labels, fresh_text=True)
    return run, prep, dict(zip(labels, text.astype(np.float64)))


def timed(method, seed, n, k, ask, synchronize):
    """The clock covers the pilot, callbacks and assembly of the probability vector."""
    pilot = None
    if method == "filter":
        pilot_rank.cache_clear()
    synchronize()
    start = time.perf_counter_ns()
    if method == "filter":
        pilot = np.random.default_rng(seed).choice(n, 32, replace=False)
        weights, info = filter_exact(n, k, ask, ids=pilot)
    elif method == "search":
        weights, count, trace = select(n, k, ask)
    else:
        raise ValueError(method)
    synchronize()
    elapsed = time.perf_counter_ns() - start
    if method == "filter":
        cache = pilot_rank.cache_info()
        assert (cache.misses, cache.hits) == (1, 0)
        info = {name: info[name] for name in ("calls", "rounds", "rank", "sampled",
                                             "first", "pilot_calls", "fallback")}
        info.update(seed=seed, pilot=" ".join(map(str, pilot)), rank_misses=cache.misses)
    else:
        info = dict(calls=count, rounds=len(trace), rank=0, sampled=0, first=32, pilot_calls=0,
                    fallback=0, seed="", pilot="", rank_misses=0)
    return weights, info, elapsed


def paired(key, ds, rows, encoder, prep, delta, folder):
    assert not any("hand" in row for row in rows)
    blank, printed = (prepare(rows, prep, view) for view in ("blank", "print"))
    base = endpoint(encoder, blank, delta)
    eligible = np.flatnonzero(base > 0)
    n = len(eligible)
    k = budget(n, 20)
    uid = [r["uid"] for r in rows]
    mi, di = PANEL.index(key), list(DATASETS).index(ds)
    print(key, ds, "pool", n, "quota", k, flush=True)
    runs, calls, probs = [], [], []
    for trial in range(-1, TRIALS):
        order = ("search", "filter")
        if (mi + di + trial) % 2:
            order = order[::-1]
        seed = 2220000 + 1000*mi + 100*di + trial
        # Keep all conversion to records, validation and console I/O outside both clocks.
        pair = []
        for place, method in enumerate(order, 1):
            requests = []

            def ask(group, j):
                ix = eligible[group]
                values, batches = [], 0
                for start in range(0, len(ix), BATCH):
                    sub = ix[start:start+BATCH]
                    idx = torch.as_tensor(sub, dtype=torch.long, device="cuda")
                    if j == 32:
                        x = printed.index_select(0, idx)
                    else:
                        t = j / 32.
                        x = (1-t)*blank.index_select(0, idx) + t*printed.index_select(0, idx)
                    values.append(compare(encoder, x, delta[sub]))
                    batches += 1
                margins = np.concatenate(values)
                requests.append((ix, j, margins, batches))
                return margins < 0

            started = timestamp()
            w, info, ns = timed(method, seed, n, k, ask, torch.cuda.synchronize)
            pair.append((place, method, started, ns, requests, w, info))

        for place, method, started, ns, transcript, w, info in pair:
            assert info["calls"] == sum(len(c[0]) for c in transcript)
            assert info["rounds"] == len(transcript)
            assert abs(w.sum() - k) < 1e-8
            tag = dict(trial=trial, method=method)
            runs.append(dict(**tag, position=place, start_utc=started, elapsed_ns=ns,
                             n=n, k=k, **info, batches=sum(c[3] for c in transcript)))
            for step, (ix, j, values, batches) in enumerate(transcript):
                assert batches == (len(ix)+BATCH-1)//BATCH
                calls.extend(dict(**tag, step=step, uid=uid[i], level=j, margin=m)
                             for i, m in zip(ix, values))
            probs.extend(dict(**tag, uid=uid[i], prob=p) for i, p in zip(eligible, w))
            print(key, ds, trial, place, method, info["calls"], info["rounds"],
                  "%.4f s" % (ns/1e9), flush=True)

    write_rows([dict(uid=u, margin=v) for u, v in zip(uid, base)], folder/"blank.csv.gz")
    write_rows(calls, folder/"calls.csv.gz")
    write_rows(probs, folder/"weights.csv.gz")
    save(runs, folder/"runs.csv")


@torch.inference_mode()
def run(args, key, cases):
    labels = sorted({r[field] for rows in cases.values() for r in rows for field in ("object", "word")})
    print("Starting", timestamp(), key, flush=True)
    encoder, prep, text = encoders(args, key, labels)
    config = dict(checkpoint=key, revision=fetch.LOCK[key]["revision"], batch=BATCH,
                  warmup_pairs=1, pairs=TRIALS, precision="FP32", tf32=False,
                  timer="perf_counter_ns", cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                  gpu=torch.cuda.get_device_name(0), python=platform.python_version(),
                  system=platform.system(), torch=torch.__version__, transformers=transformers.__version__,
                  numpy=np.__version__, open_clip=open_clip.__version__, timm=timm.__version__,
                  program={s:fingerprint(s+".py") for s in
                           ("time_filter", "measure_time", "measure_panel_time", "opacity",
                            "exact", "split_search", "confirmation", "dense", "paired_data")})
    for ds, rows in cases.items():
        if ds not in args.data:
            continue
        folder = args.results / "filter_time" / key / ds
        folder.mkdir(exist_ok=False, parents=True)
        (folder / "config.json").write_bytes((json.dumps(dict(**config, dataset=ds), indent=2)+"\n").encode())
        delta = np.stack([text[row["object"]]-text[row["word"]] for row in rows])
        paired(key, ds, rows, encoder, prep, delta, folder)
        torch.cuda.empty_cache()
    print("Completed", timestamp(), key, flush=True)


def main(args):
    assert torch.cuda.is_available() and BATCH == 32 and __debug__
    assert list(DATASETS) == ["scam", "rta"]
    torch.manual_seed(1701)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    args.device = "cuda"
    for name in args.only:
        for ds in args.data:
            path = args.results / "filter_time" / name / ds
            if path.exists():
                raise FileExistsError(path)
    cases = {ds:pairs_without_hand(args.cache, ds) for ds in DATASETS}
    for key in PANEL:
        if key in args.only:
            run(args, key, cases)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--endpoint", default="https://huggingface.co")
    p.add_argument("--only", nargs="+", choices=PANEL, default=PANEL)
    p.add_argument("--data", nargs="+", choices=tuple(DATASETS), default=list(DATASETS))
    main(p.parse_args())

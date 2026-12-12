"""Validate the search by making only the selected image calls on OpenAI B/32.

All live decisions are complete before this program opens a single saved
margin. The model receives only the blank, the matched print and mixtures.
Each eligible case incurs a separate full query in search and pilot.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from encode import encode_labels, load_model
from metrics import budget
from opacity import from_scores, select
from paired_data import DATASETS, load, rgb, templates
from pilot import probe, SEED
from project import write_rows
from split_search import select_split, pilot_rank, draw_seed

KEY = "b32"


def pairs_without_hand(cache, ds):
    # Read and validate three-view archive structure once, then remove H.
    return [{k: v for k, v in r.items() if k != "hand"} for r in load(cache, ds)]


def run_pool(ds, pairs, model, proc, vectors, device, pilot_seed, split=False):
    diff = np.stack([vectors[r["object"]]-vectors[r["word"]] for r in pairs])
    transcript = []

    def ask(ids, j, stage):
        items = []
        for start in range(0, len(ids), 32):
            ix = ids[start:start+32]
            roles = ("blank",) if j == 0 else (("print",) if j == 32 else ("blank", "print"))
            imgs = [rgb(pairs[idx], role) for idx in ix for role in roles]
            x = proc(images=imgs, return_tensors="pt").pixel_values.to(device)
            if len(roles) == 2:
                alpha = j/32
                x = (1-alpha)*x[::2] + alpha*x[1::2]
            feats = F.normalize(model.get_image_features(pixel_values=x), dim=-1)
            m = np.einsum("nd,nd->n", feats.cpu().numpy().astype(np.float64), diff[ix])
            assert np.isfinite(m).all() and (m != 0).all()
            items.append(m < 0)
        decisions = np.concatenate(items)
        assert len(decisions) == len(ids)
        transcript.extend(dict(dataset=ds, uid=pairs[i]["uid"], policy=stage,
                               level=j, chose_word=int(v)) for i, v in zip(ids, decisions))
        return decisions

    eligible = np.flatnonzero(~ask(np.arange(len(pairs)), 0, "blank"))
    n = len(eligible)
    k = budget(n, 20)
    print(ds, "eligible", n, "budget", k, flush=True)
    if split:
        sample_seed = draw_seed(0, list(DATASETS).index(ds), 32)
        ids = np.random.default_rng(sample_seed).choice(n, 32, replace=False)
        rank, tail = pilot_rank(n, k, len(ids))
        selected, details = select_split(n, k, lambda ix, j: ask(eligible[ix], j, "split"),
                                         ids=ids, rank=rank)
        assert len(transcript) == len(pairs) + details["calls"]
        print("split", details, flush=True)
        return transcript, dict(uids=[pairs[i]["uid"] for i in eligible], k=k,
                                details=dict(rank=rank, tail=tail, **details),
                                split=selected, split_calls=details["calls"])
    search, qs, trace = select(n, k, lambda ids, j: ask(eligible[ids], j, "search"))
    print("search", qs, trace, flush=True)
    sampled = np.random.default_rng(pilot_seed).choice(n, 64, replace=False)
    level, flags, qp = probe(n, sampled, lambda ids, j: ask(eligible[ids], j, "pilot"))
    pilot = from_scores(~flags, k)
    print("pilot", qp, "level", level, flush=True)
    assert len(transcript) == len(pairs) + qs + qp
    return transcript, dict(uids=[pairs[i]["uid"] for i in eligible], k=k, search=search,
                            pilot=pilot, search_calls=qs, pilot_calls=qp, pilot_level=level)


def audit(root, calls, runs):
    grid = pd.read_csv(root / "grid_b32.csv.gz", float_precision="round_trip",
                       keep_default_na=False).set_index("uid")
    assert grid.index.is_unique
    record = pd.DataFrame(calls)
    assert not record.duplicated(["uid", "policy", "level"]).any()
    report = {}
    for ds, run in runs.items():
        d = grid[grid.dataset == ds]
        q = record[record.dataset == ds]
        stats = {}
        for policy, rows in q.groupby("policy"):
            wrong = 0
            for j, group in rows.groupby("level"):
                column = {0: "b", 32: "p"}.get(j, f"g{j:02d}")
                expected = d.loc[group.uid, column].to_numpy() < 0
                wrong += int((expected != group.chose_word.to_numpy()).sum())
            stats[policy] = {"calls": len(rows), "bit_disagreements": wrong}
        y = d.loc[run["uids"], "h"].to_numpy() < 0
        for method in (("split",) if "split" in run else ("search", "pilot")):
            assert stats[method]["calls"] == run[method+"_calls"]
            stats[method]["hits"] = float(run[method] @ y)
            stats[method]["recall"] = float(run[method] @ y / y.sum())
        extra = {"details": run["details"]} if "split" in run else {"pilot_level": run["pilot_level"]}
        report[ds] = dict(total=len(d), eligible=len(y), failures=int(y.sum()),
                          quota=run["k"], **extra, **stats)
    return report


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--split", action="store_true", help="Separate live check for the sampled first split")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.manual_seed(1701)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = {ds: pairs_without_hand(args.cache, ds) for ds in DATASETS}
    labels = sorted({r[k] for pairs in data.values() for r in pairs for k in ("object","word")})
    model, tok, proc = load_model(args.cache, KEY, args.device)
    text = encode_labels(model, tok, labels, templates(args.cache), KEY, args.device)
    vectors = dict(zip(labels, text["ensemble"].astype(np.float64)))
    calls, runs = [], {}
    for idx, (ds, pairs) in enumerate(data.items()):
        batch, run = run_pool(ds, pairs, model, proc, vectors, args.device, SEED + 200*idx + 64, args.split)
        calls.extend(batch)
        runs[ds] = run
    stem = "live_split" if args.split else "live"
    write_rows(calls, args.results / (stem + "_queries.csv.gz"))
    report = audit(args.results, calls, runs)
    text = json.dumps(report, indent=2)
    print(text)
    (args.results / (stem + ".json")).write_bytes((text+"\n").encode("utf8"))


if __name__ == "__main__":
    main()

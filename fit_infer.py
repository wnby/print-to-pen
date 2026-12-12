"""Measure Fit: the same 32 writers without stretching to fill the box.

This code never reads the Box answers, even for an identical image.
"""
import argparse
import csv
import gc
import json
from pathlib import Path
import time

import numpy as np
import PIL
import torch
import transformers

from encode import load_model
from fetch import LOCK
from fit_pixels import render
from paired_data import MODELS
from project import write_rows
from writer_infer import direction_vectors, file_sha, identities, on_hand
from writer_pixels import background, validate_font
from writer_sources import HERE, base, crop_bytes, csv_bytes, digest, require, stamp


@torch.inference_mode()
def run(args):
    out = args.results
    dest,hand,layout,images = (out/name for name in
        ("fit_measure.json","fit_hand.csv.gz","fit_patches.csv","fit_composites.csv.gz"))
    require(not dest.exists() and not hand.exists(),"Use a new output folder for replication")
    source_files = identities()
    extra = {name:file_sha(HERE/name) for name in ("fit_pixels.py","fit_infer.py","workflow/fit.md")}
    record = dict(start=stamp(),source_sha256={**source_files,**extra},
        runs={},environment=dict(device=args.device,torch=str(torch.__version__),cuda=torch.version.cuda,
                transformers=transformers.__version__,pillow=PIL.__version__,numpy=np.__version__,
                gpu=torch.cuda.get_device_name(0) if args.device=="cuda" else None))
    validate_font()
    scenes,photos,crops = base(args.writer_cache,out)
    prior = json.loads((out/"writer_measure.json").read_bytes())
    require(prior["source_sha256"]==source_files, "Box inference code changed")
    require(prior["environment"]==record["environment"], "Run both fits with the same environment")
    for field,name in (("issue_sha256","writer_issue.json"),("ranks_sha256","writer_ranks.csv.gz"),
                       ("ink_sha256","writer_ink.json"),("patches_sha256","writer_patches.csv"),
                       ("composites_sha256","writer_composites.csv.gz")):
        require(prior[field]==file_sha(out/name),"Changed record: "+name)
    require(all(file_sha(out/name)==value for name,value in prior["design"].items()),"Design changed")
    record.update(primary_sha256=file_sha(out/"writer_measure.json"),ranks_sha256=prior["ranks_sha256"],
                  ink_sha256=prior["ink_sha256"],design=prior["design"])
    data = crop_bytes(args.writer_cache,crops)
    entries = json.loads((out/"writer_ink.json").read_bytes())["files"]
    require({(e["writer"],e["word"]):e["sha256"] for e in entries} ==
            {k:digest(v) for k,v in data.items()},"Word scan change")
    with (out/"writer_patches.csv").open(encoding="utf8",newline="") as f:
        primary = {(v["writer"],v["word"]):v for v in csv.DictReader(f)}
    objects = [background(photos[r["uid"]]) for r in scenes]
    patches,writers,meta,composites = render(scenes, objects, crops, data, primary)
    layout.write_bytes(csv_bytes(meta))
    write_rows(composites,images)
    record.update(patches_sha256=file_sha(layout),composites_sha256=file_sha(images))
    print(stamp(), "Rendered",len(composites),"Fit inputs")
    result=[]
    for key in MODELS:
        started,clock = stamp(),time.monotonic()
        model,tok,proc = load_model(args.cache,key,args.device)
        diff,sha = direction_vectors(model,tok,scenes,args.cache,key,args.device)
        require(sha==prior["runs"][key]["text_sha256"] and
                LOCK[key]["revision"]==prior["runs"][key]["revision"],"Feature or revision mismatch")
        part = list(on_hand(scenes,objects,patches,writers,(model,proc,args.device),diff,key))
        require(len(part)==36864,"Partial model run")
        result.extend(part)
        record["runs"][key]=dict(text_sha256=sha,revision=LOCK[key]["revision"],begin=started,
                                 end=stamp(),margins=len(part))
        print(stamp(),"Fit",key,len(part),"margins",f"{time.monotonic()-clock:.1f}s",flush=True)
        del model,tok,proc,part
        gc.collect()
        if args.device=="cuda":
            torch.cuda.empty_cache()
    require(len(result)==221184,"Incomplete scores")
    write_rows(result,hand)
    record.update(hand_sha256=file_sha(hand),end=stamp())
    dest.write_bytes((json.dumps(record,indent=2)+"\n").encode("utf8"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--writer-cache",type=Path,default=Path("writer-cache"))
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1701)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    run(p.parse_args())

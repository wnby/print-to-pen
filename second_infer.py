"""Issue new photo rankings. Only the later phase can open handwriting inputs."""
import argparse
from pathlib import Path
import gc
import json
import time
import torch
import transformers
import numpy as np
import PIL

from encode import load_model
from fetch import LOCK
from fit_pixels import fit_patch
from writer_infer import (make_issue, on_hand, issue_views, direction_vectors, identities,
                          file_sha, background, mount, validate_font)
from writer_sources import HERE, stamp, require, digest, csv_bytes, crop_bytes
from project import write_rows
from second_panel import MODELS, PEOPLE, DESIGN, PREVIOUS, load_design, signature


def source_record():
    return {**identities(), **signature(HERE,("second_panel.py","second_infer.py","fit_pixels.py",
        "workflow/fit.md","workflow/second_panel.md","workflow/direct_clock.md"))}


def checked_ink(cache, root, crops):
    ink=json.loads((root/"second_ink.json").read_bytes())
    require(ink["issue_sha256"]==file_sha(root/"second_issue.json") and
            ink["ranks_sha256"]==file_sha(root/"second_ranks.csv.gz"),"Issue record changed")
    data=crop_bytes(cache,crops)
    require(ink["scans"]=={w+"/"+t:digest(blob) for (w,t),blob in data.items()}, "Crop changed")
    return data


def render(scenes,objects,crops,data):
    patches,log={},[]
    for row in crops:
        pair=row["writer"],row["word"]
        card, fields=fit_patch(data[pair],pair[1])
        patches[pair]=card
        log.append(dict(writer=pair[0],word=pair[1],**fields))
    composites=[]
    for r,obj in zip(scenes,objects):
        for w in PEOPLE:
            image=mount(obj,patches[w,r["word"]])
            composites.append(dict(uid=r["uid"],writer=w,sha256=digest(image.tobytes())))
    require(len(log)==384 and len(composites)==24576,"Expected panel size")
    return patches,log,composites


def configure():
    torch.manual_seed(1701)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    validate_font()


@torch.inference_mode()
def run(args):
    configure()
    out=args.results
    issue=args.phase=="issue"
    prefix="second_issue" if issue else "second_measure"
    dest=out/(prefix+".json")
    result=out/("second_ranks.csv.gz" if issue else "second_hand.csv.gz")
    require(not result.exists() and not dest.exists(),"Use separate output for a new measurement")
    record=dict(start=stamp(),source_sha256=source_record(),design=signature(out,DESIGN),
                earlier=signature(args.source,PREVIOUS),device=args.device,torch=str(torch.__version__),
                cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0) if args.device=="cuda" else None,
                transformers=transformers.__version__,pillow=PIL.__version__,numpy=np.__version__,
                batch=32,runs={})
    scenes,photos,crops,_=load_design(args.writer_cache,out,args.source)
    objects=[background(photos[r["uid"]]) for r in scenes]
    if issue:
        views,meta=issue_views(scenes,objects)
        (out/"second_views.csv").write_bytes(csv_bytes(meta))
        record.update(signature(out,("second_views.csv",)))
    else:
        previous=json.loads((out/"second_issue.json").read_bytes())
        require(all(previous[k]==record[k] for k in ("design","source_sha256","earlier")),
                "Changed inputs after issuing the lists")
        record["before_measure"]=signature(out,("second_issue.json","second_ink.json","second_ranks.csv.gz",
                                                "direct_trials.csv","direct_queries.csv.gz","direct_time.json"))
        data=checked_ink(args.writer_cache,out,crops)
        patches,log,composites=render(scenes,objects,crops,data)
        (out/"second_patches.csv").write_bytes(csv_bytes(log))
        write_rows(composites,out/"second_composites.csv.gz")
        record.update(signature(out,("second_patches.csv","second_composites.csv.gz")))
    rows=[]
    for key in MODELS:
        start=stamp()
        begin=time.monotonic()
        model,tok,proc=load_model(args.cache,key,args.device)
        diff,sha=direction_vectors(model,tok,scenes,args.cache,key,args.device)
        enc=(model,proc,args.device)
        if issue:
            values=make_issue(scenes,views,enc,diff,key)
        else:
            require(previous["runs"][key]["text_sha256"]==sha, "Text features changed")
            values=list(on_hand(scenes,objects,patches,PEOPLE,enc,diff,key))
        record["runs"][key]=dict(revision=LOCK[key]["revision"],text_sha256=sha,
                                  begin=start,end=stamp(),margins=len(values)*(2 if issue else 1))
        print(stamp(),args.phase,key,len(values),"rows",f"{time.monotonic()-begin:.2f}s",flush=True)
        rows.extend(values)
        del model,proc,tok,enc,values
        gc.collect()
        if args.device=="cuda":
            torch.cuda.empty_cache()
    require(len(rows)==(4608 if issue else 147456),"Response ledger size")
    write_rows(rows,result)
    record["ranks_sha256" if issue else "hand_sha256"]=file_sha(result)
    record["end"]=stamp()
    dest.write_bytes((json.dumps(record,indent=2)+"\n").encode())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("issue","measure"))
    parser.add_argument("--writer-cache",type=Path,default=Path("writer-cache"))
    parser.add_argument("--cache",type=Path,default=Path("cache"))
    parser.add_argument("--results",type=Path,default=Path("results"))
    parser.add_argument("--source",type=Path,default=Path("results"))
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda" if torch.cuda.is_available() else "cpu")
    run(parser.parse_args())

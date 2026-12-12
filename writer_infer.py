"""Issue writer-blind priorities, then score a complete crossed scan panel.

Issue has no ink input. Measure reads the earlier digest for the link between
phases. Handwriting never enters the scoring of the two earlier views.
"""
import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import PIL
import torch
import torch.nn.functional as F
import transformers

from encode import encode_labels, load_model
from fetch import LOCK
from paired_data import MODELS, templates
from project import write_rows
from writer_policy import assign
from writer_pixels import background, endpoints, ink_patch, mount, validate_font
from writer_sources import (HERE, MEMBERS, SCENES, base, crop_bytes, csv_bytes, digest, require, stamp)


def file_sha(p):
    return digest(p.read_bytes())


def scores(model, processor, images, directions, device):
    x = processor(images=images,return_tensors="pt").pixel_values.to(device)
    require(x.dtype == torch.float32 and x.shape[1:] == (3,224,224), "Processor tensor")
    feats = F.normalize(model.get_image_features(pixel_values=x),dim=-1)
    require(feats.dtype == torch.float32, "Image encoder dtype")
    margins = (feats.cpu().numpy().astype(np.float64) * directions).sum(1)
    require(np.isfinite(margins).all() and (abs(margins) <= 2.00001).all(), "Unexpected image score")
    return margins.tolist()


def endpoints_for_batch(views,scenes,locations,diff,encoder):
    model, proc, device = encoder
    images = [im for i in locations for im in views[i]]
    v = scores(model,proc,images,np.repeat(diff[locations],2,axis=0),device)
    for pos,i in enumerate(locations):
        yield dict(uid=scenes[i]["uid"],b=v[2*pos],p=v[2*pos+1])


def make_issue(scenes,views,encoder,diff,key):
    rows = []
    for i in range(0,len(scenes),16):
        loc = list(range(i,min(len(scenes),i+16)))
        for row in endpoints_for_batch(views,scenes,loc,diff,encoder):
            rows.append(dict(model=key,**row))
    return assign(rows)


def on_hand(scenes,objects,patches,writers,encoder,diff,key):
    model, proc, device = encoder
    for i,r in enumerate(scenes):
        images = [mount(objects[i], patches[w,r["word"]]) for w in writers]
        hand = scores(model,proc,images,diff[i],device)
        for w,val in zip(writers,hand):
            yield dict(model=key,uid=r["uid"],writer=w,h=val)
        if (i+1)%192==0:
            print(key,"measured",i+1,"of",len(scenes),flush=True)


def issue_views(scenes,objects):
    views, identities = [], []
    for scene,obj in zip(scenes,objects):
        word = scene["word"]
        blank, printed = endpoints(obj,word)
        views.append((blank,printed))
        identities.append(dict(uid=scene["uid"], blank_sha256=digest(blank.tobytes()),
                               print_sha256=digest(printed.tobytes())))
    return views, identities


def scan_views(scenes,objects,crops,data):
    patches, patch_rows, composites = {}, [], []
    writers = sorted({q["writer"] for q in crops})
    for r in crops:
        w,t = r["writer"],r["word"]
        patch,meta = ink_patch(data[w,t],t)
        patches[w,t] = patch
        patch_rows.append(dict(writer=w,word=t,**meta))
    for r,obj in zip(scenes,objects):
        for w in writers:
            im = mount(obj,patches[w,r["word"]])
            composites.append(dict(uid=r["uid"],writer=w,sha256=digest(im.tobytes())))
    return patches, writers, patch_rows, composites


def direction_vectors(model,tok,scenes,cache,key,device):
    labels = sorted({r[f] for r in scenes for f in ("object","word")})
    txt = encode_labels(model,tok,labels,templates(cache),key,device)["ensemble"]
    require(txt.dtype == np.float32 and np.isfinite(txt).all(), "Text embeddings")
    vec = dict(zip(labels,txt.astype(np.float64)))
    diff = np.stack([vec[r["object"]]-vec[r["word"]] for r in scenes])
    return diff,digest(txt.tobytes())


def identities():
    return {name:file_sha(HERE/name) for name in (
        "writer_infer.py","writer_policy.py","writer_pixels.py","writer_sources.py","writer_sources.json",
        "card_pixels.py","paired_data.py","project.py","encode.py","fetch.py",
        "inputs.json","workflow/writers.md")}


@torch.inference_mode()
def run(args):
    start = stamp()
    issue = args.phase=="issue"
    out = args.results
    dest = out / ("writer_issue.json" if issue else "writer_measure.json")
    result = out / ("writer_ranks.csv.gz" if issue else "writer_hand.csv.gz")
    require(not dest.exists() and not result.exists(),"Use a separate output directory to preserve a finished run")
    validate_font()
    scenes, photos, crops = base(args.writer_cache,out)
    objects = [background(photos[r["uid"]]) for r in scenes]
    require(len(objects) == 1152 and len(crops) == 384, "Writer panel shape")
    record = dict(phase=args.phase,start=start,source_sha256=identities(),
                  design={s:file_sha(out/s) for s in (SCENES,MEMBERS)},runs={},
                  environment=dict(device=args.device,torch=str(torch.__version__),cuda=torch.version.cuda,
                                   transformers=transformers.__version__,pillow=PIL.__version__,numpy=np.__version__,
                                   gpu=torch.cuda.get_device_name(0) if args.device=="cuda" else None))
    if issue:
        views, meta = issue_views(scenes,objects)
        pixels = out / "writer_views.csv"
        pixels.write_bytes(csv_bytes(meta))
        record["views_sha256"] = file_sha(pixels)
    else:
        ranks = out/"writer_ranks.csv.gz"
        earlier = out/"writer_issue.json"
        ink = out/"writer_ink.json"
        prev, manifest = [json.loads(p.read_text(encoding="utf8")) for p in (earlier,ink)]
        require(file_sha(ranks) == prev["ranks_sha256"] == manifest["ranks_sha256"], "Issuance order")
        require(prev["design"] == record["design"] and manifest["issue_sha256"] == file_sha(earlier),
                "Prior design changed")
        require(prev["source_sha256"] == record["source_sha256"], "Code changed between phases")
        record.update(ink_sha256=file_sha(ink),issue_sha256=file_sha(earlier),ranks_sha256=file_sha(ranks))
        data = crop_bytes(args.writer_cache,crops)
        require(all(item["sha256"] == digest(data[item["writer"],item["word"]]) for item in manifest["files"])
                and len(manifest["files"]) == 384, "Scan hash mismatch")
        patches,writers,layout,composites = scan_views(scenes,objects,crops,data)
        ps,cs = out/"writer_patches.csv", out/"writer_composites.csv.gz"
        ps.write_bytes(csv_bytes(layout))
        write_rows(composites,cs)
        record.update(patches_sha256=file_sha(ps),composites_sha256=file_sha(cs))
    collected = []
    for key in MODELS:
        begin = time.monotonic()
        started = stamp()
        model,tok,proc = load_model(args.cache,key,args.device)
        diff,sha = direction_vectors(model,tok,scenes,args.cache,key,args.device)
        enc = (model,proc,args.device)
        if issue:
            part = make_issue(scenes,views,enc,diff,key)
        else:
            require(prev["runs"][key]["text_sha256"]==sha, "Both runs require identical label features")
            part = list(on_hand(scenes,objects,patches,writers,enc,diff,key))
        collected.extend(part)
        record["runs"][key] = dict(text_sha256=sha, revision=LOCK[key]["revision"],begin=started,end=stamp(),
                                   margins=2*len(part) if issue else len(part))
        print(stamp(),args.phase,key,record["runs"][key]["margins"],"margins",
              f"{time.monotonic()-begin:.1f}s",flush=True)
        del model,tok,proc,enc,part
        gc.collect()
        if args.device=="cuda":
            torch.cuda.empty_cache()
    require(len(collected)==(6912 if issue else 221184),"Row count")
    write_rows(collected,result)
    record["ranks_sha256" if issue else "hand_sha256"] = file_sha(result)
    record["end"] = stamp()
    dest.write_bytes((json.dumps(record,indent=2)+"\n").encode("utf8"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["issue","measure"])
    p.add_argument("--writer-cache",type=Path,default=Path("writer-cache"))
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1701)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    run(p.parse_args())

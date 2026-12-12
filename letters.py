"""Measure letter-order and glyph-orientation controls. See workflow/letters.md."""
import argparse
import gc
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from encode import load_model
from fetch import LOCK
from paired_data import DATASETS, MODELS, load, rgb
from patch_views import extract
from letter_tiles import ROLES, make, render
from project import write_rows


def prepare(cache, ds):
    # Discard handwritten bytes before constructing any conditions.
    items=[{k:r[k] for k in ("uid","object","word","blank","print")} for r in load(cache,ds)]
    for r in items:
        b=rgb(r,"blank")
        src=extract(b,rgb(r,"print"))[0]
        del r["print"]
        r["carrier"]=make(b,r["word"],src)
    return items


@torch.inference_mode()
def measure(args, model_id, data):
    model, _, preprocess = load_model(args.cache,model_id,args.device)
    out = []
    for ds, rows in data.items():
        start = time.monotonic()
        with np.load(args.cache/"embeddings"/f"{ds}_{model_id}.npz",allow_pickle=False) as f:
            assert f["ids"].tolist() == [s["uid"] for s in rows]
            assert f["model"].item()==model_id and f["revision"].item()==LOCK[model_id]["revision"]
            vectors=dict(zip(f["labels"].tolist(),f["ensemble"].astype(np.float64)))
        for i in range(0,len(rows),args.batch):
            batch = rows[i:i+args.batch]
            imgs = [v for r in batch for v in render(rgb(r,"blank"),*r["carrier"][:2])]
            x = preprocess(images=imgs,return_tensors="pt").pixel_values.to(args.device)
            image = F.normalize(model.get_image_features(pixel_values=x),dim=-1)
            z = image.cpu().numpy().astype(np.float64).reshape(len(batch),4,-1)
            for r,f in zip(batch,z):
                m=f@(vectors[r["object"]]-vectors[r["word"]])
                assert np.isfinite(m).all() and not (m==0).any()
                if r["word"] == r["word"][::-1]:
                    assert max(abs(m[0]-m[1]),abs(m[2]-m[3])) < 1e-5
                out.append(dict(dataset=ds,model=model_id,uid=r["uid"],object=r["object"],word=r["word"],
                                **dict(zip(ROLES,m))))
            if i%(args.batch*50)==0 or i+len(batch)==len(rows):
                print(model_id,ds,i+len(batch),"/",len(rows),f"{time.monotonic()-start:.1f}s",flush=True)
    write_rows(out,args.results/("letter_"+model_id+".csv.gz"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--only",nargs="+",choices=MODELS,default=MODELS)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch",type=int,default=6)
    p.add_argument("--geometry-only",action="store_true")
    args=p.parse_args()
    args.results.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(1701)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    data={ds:prepare(args.cache,ds) for ds in DATASETS}
    meta=[dict(dataset=ds,uid=r["uid"],word=r["word"],**r["carrier"][2]) for ds,records in data.items() for r in records]
    write_rows(meta,args.results/"letter_layout.csv.gz")
    print(len(meta),"carriers",sum(r["palindrome"] for r in meta),"palindromes",flush=True)
    if args.geometry_only:
        return
    for model in args.only:
        measure(args,model,data)
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__=="__main__":
    main()

"""Measure the effects of the four predefined patch interventions."""
import argparse
import gc
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from analyze import write_table
from encode import load_model
from fetch import LOCK
from paired_data import DATASETS, MODELS, load, rgb
from patch_views import ROLES, extract, render
from project import write_rows


def prepare(cache, ds):
    return [dict(uid=r["uid"],object=r["object"],word=r["word"],blank=r["blank"],
                 rect=extract(rgb(r,"blank"),rgb(r,"print"))) for r in load(cache,ds)]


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
            imgs = [v for r in batch for v in render(rgb(r,"blank"),*r["rect"][:3])]
            x = preprocess(images=imgs,return_tensors="pt").pixel_values.to(args.device)
            image = F.normalize(model.get_image_features(pixel_values=x),dim=-1)
            z = image.cpu().numpy().astype(np.float64).reshape(len(batch),4,-1)
            for r,f in zip(batch,z):
                m=f@(vectors[r["object"]]-vectors[r["word"]])
                assert np.isfinite(m).all() and not (m==0).any()
                out.append(dict(dataset=ds,model=model_id,uid=r["uid"],object=r["object"],word=r["word"],
                                **dict(zip(ROLES,m))))
            if i%(args.batch*50)==0 or i+len(batch)==len(rows):
                print(model_id,ds,i+len(batch),"/",len(rows),f"{time.monotonic()-start:.1f}s",flush=True)
    write_rows(out,args.results/("patch_"+model_id+".csv.gz"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--only",nargs="+",choices=MODELS,default=MODELS)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch",type=int,default=6)
    args=p.parse_args()
    torch.manual_seed(1701)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    data={ds:prepare(args.cache,ds) for ds in DATASETS}
    meta=[dict(dataset=ds,uid=r["uid"],**r["rect"][3]) for ds,records in data.items() for r in records]
    write_table(meta,args.results/"patch_geometry.csv")
    print(len(meta),"patches",flush=True)
    for model in args.only:
        measure(args,model,data)
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__=="__main__":
    main()

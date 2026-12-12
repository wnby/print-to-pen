"""Recompute every B/32 view from the input files using a CPU-only install.

Only writer_scenes.csv and writer_members.csv are read from the design
directory. This program does not load scores or import the GPU pipeline.
"""
import argparse
import csv
from datetime import datetime, timezone
from fractions import Fraction
import gzip
from hashlib import sha1, sha256
import io
import json
import math
from pathlib import Path
import sys
import time

import matplotlib
import numpy as np
import PIL
from PIL import Image
import torch
import transformers
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

from verify_writer_inputs import cvl_directory, digest, photos, printed, read, scanned
from verify_fit_pixels import fitted


ROOT=Path(__file__).resolve().parent


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def check_model(folder):
    """Enforce the actual repository file sizes and Git or LFS identities."""
    spec=json.loads((ROOT/"inputs.json").read_bytes())["b32"]
    for name,ref in spec["files"].items():
        file=folder/name
        n=file.stat().st_size
        assert n==ref["bytes"],name
        if "sha256" in ref:
            h,wanted=sha256(),ref["sha256"]
        else:
            h,wanted=sha1(f"blob {n}\0".encode()),ref["git"]
        with file.open("rb") as f:
            for block in iter(lambda:f.read(1024*1024),b""):
                h.update(block)
        assert h.hexdigest()==wanted,name
    return spec["revision"]


def cards(cache,members,ids,words):
    """All 66 views per photograph with two layouts interleaved by writer."""
    scans={(v["writer"],v["word"]):v for v in members}
    panels={}
    for word in words:
        card,area=printed(word)
        pictures=[("blank","",np.full_like(card,255)),("print","",card)]
        for who in ids:
            row=scans.pop((who,word))
            blob=(cache/"crops"/Path(row["member"]).name).read_bytes()
            box,meta=scanned(blob,area)
            fit,alt=fitted(blob,word)
            assert digest(box)==alt["box_sha256"]
            pictures.extend([("box",who,box),("fit",who,fit)])
        assert len(pictures)==66
        panels[word]=pictures
    assert not scans
    return panels


def frames(blob,panel):
    with Image.open(io.BytesIO(blob)) as image:
        width,height=image.size
        w,h=(round(Fraction(512*n,max(width,height))) for n in (width,height))
        obj=image.convert("RGB").resize((w,h),Image.Resampling.LANCZOS)
    canvas=Image.new("RGB",(512,512),"white")
    canvas.paste(obj,((512-w)//2,(512-h)//2))
    views=[]
    for name,writer,patch in panel:
        frame=canvas.copy()
        frame.paste(Image.fromarray(patch),(128,352))
        views.append((name,writer,frame))
    return views


def unit(x):
    return x/x.norm(p=2,dim=-1,keepdim=True)


@torch.inference_mode()
def measure(opts):
    if torch.version.cuda is not None or torch.cuda.is_available():
        raise RuntimeError("This repeat requires a CPU-only PyTorch installation.")
    torch.set_num_threads(opts.threads)
    torch.set_num_interop_threads(1)
    target=opts.out/"writer_cpu.csv.gz"
    log=opts.out/"writer_cpu.json"
    assert not target.exists() and not log.exists()
    opts.out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    record=dict(start=now(),model="b32",device="cpu",threads=opts.threads,batch=22,
                python=sys.version.split()[0],torch=str(torch.__version__),transformers=transformers.__version__,
                numpy=np.__version__,pillow=PIL.__version__,matplotlib=matplotlib.__version__)
    files=("writer_cpu.py","verify_writer_inputs.py","verify_fit_pixels.py","inputs.json",
           "writer_sources.json","workflow/templates.json","workflow/writer_cpu.md")
    record["files"]={name:digest((ROOT/name).read_bytes()) for name in files}
    record["design"]={name:digest((opts.design/name).read_bytes()) for name in ("writer_scenes.csv","writer_members.csv")}
    directory=opts.cache/"b32"
    record["revision"]=check_model(directory)
    members=list(read(opts.design/"writer_members.csv"))
    scenes=list(read(opts.design/"writer_scenes.csv"))
    people=cvl_directory(opts.writer_cache,members)
    words=sorted({v["word"] for v in scenes})
    assert len(people)==32 and len(scenes)==1152 and len(words)==12
    panels=cards(opts.writer_cache,members,people,words)
    text=CLIPTokenizerFast.from_pretrained(directory,local_files_only=True)
    vision=CLIPImageProcessor.from_pretrained(directory,local_files_only=True)
    model=CLIPModel.from_pretrained(directory,local_files_only=True,weights_only=True).cpu().float().eval()
    templates=json.loads((ROOT/"workflow/templates.json").read_bytes())
    assert len(templates)==32
    vectors={}
    for name in sorted(set(words)|{v["object"] for v in scenes}):
        tokens=text([p.format(name) for p in templates],padding=True,return_tensors="pt")
        vectors[name]=unit(model.get_text_features(**tokens).mean(0)).double()
    print(now(),"Encoded",len(vectors),"labels in separate batches.",flush=True)
    records=[]
    for i,(scene,blob) in enumerate(photos(opts.writer_cache,scenes),1):
        word=scene["word"]
        array=frames(blob,panels[word])
        for a in range(0,len(array),22):
            part=array[a:a+22]
            pixels=vision(images=[v[2] for v in part],return_tensors="pt").pixel_values
            features=unit(model.get_image_features(pixel_values=pixels)).double()
            obj=features @ vectors[scene["object"]]
            alternative=features @ vectors[word]
            for (view,person,image),score in zip(part,(obj-alternative).tolist()):
                assert math.isfinite(score)
                records.append((scene["uid"],view,person,digest(image.tobytes()),score))
        if i in (1,12) or i%48==0:
            print(now(),i,"of",len(scenes),"photos,",len(records),"views,",round(time.monotonic()-start,2),"s",flush=True)
    assert len(records)==76032
    buf=io.StringIO()
    out=csv.writer(buf,lineterminator="\n")
    out.writerow(("uid","view","writer","rgb_sha256","margin"))
    out.writerows(records)
    with target.open("xb") as f, gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0) as gz:
        gz.write(buf.getvalue().encode("utf8"))
    record.update(margins=len(records),sha256=digest(target.read_bytes()),end=now())
    with log.open("xb") as f:
        f.write((json.dumps(record,indent=2)+"\n").encode("utf8"))
    print("Saved",len(records),"CPU measurements.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=Path("cache"))
    parser.add_argument("--writer-cache",type=Path,default=Path("writer-cache"))
    parser.add_argument("--design",type=Path,default=ROOT/"results")
    parser.add_argument("--out",type=Path,required=True,help="A fresh output directory")
    parser.add_argument("--threads",type=int,default=3)
    args=parser.parse_args()
    if not __debug__ or args.threads<1:
        parser.error("Enable assertions and use at least one thread")
    measure(args)

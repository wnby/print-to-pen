"""Generate independent fixed-card views using just the blank and a word."""
import argparse
from functools import lru_cache
import gc
from hashlib import sha256
from pathlib import Path
import time

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

from encode import load_model
from fetch import LOCK
from paired_data import DATASETS, MODELS, load, rgb
from project import write_rows

FONT = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
BOX = (128, 352, 384, 442)
ROLES = ("empty", "mirrored", "card")


@lru_cache(maxsize=None)
def glyphs(word):
    """Center the visible ink, including glyphs with negative bearings."""
    empty = Image.new("RGB",(256,90),"white")
    ink = empty.copy()
    painter = ImageDraw.Draw(ink)
    for size in range(48, 0, -1):
        font = ImageFont.truetype(str(FONT), size, layout_engine=ImageFont.Layout.BASIC)
        x0,y0,x1,y1 = painter.textbbox((0,0), word, font=font)
        if x1-x0 <= 236 and y1-y0 <= 70:
            break
    painter.text(((256-x1+x0)//2-x0,(90-y1+y0)//2-y0),word,font=font,fill="black")
    rev = ink.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    assert ink.histogram() == rev.histogram() and ink.tobytes() != empty.tobytes()
    return (empty, rev, ink), size, sha256(ink.tobytes()).hexdigest()


def render(blank, word):
    assert blank.mode == "RGB" and blank.size == (512,512)
    patches, _, _ = glyphs(word)
    out = []
    for patch in patches:
        canvas = blank.copy()
        canvas.paste(patch, BOX)
        out.append(canvas)
    return out


@torch.inference_mode()
def run(args, key, inputs):
    model, _, processor = load_model(args.cache, key, args.device)
    result = []
    for ds, cases in inputs.items():
        begin = time.monotonic()
        with np.load(args.cache / "embeddings" / f"{ds}_{key}.npz", allow_pickle=False) as f:
            assert f["model"].item()==key and f["revision"].item() == LOCK[key]["revision"]
            assert f["ids"].tolist() == [x["uid"] for x in cases]
            wordvec = dict(zip(f["labels"].tolist(), f["ensemble"].astype(np.float64)))
        for i in range(0,len(cases),args.batch):
            group = cases[i:i+args.batch]
            ims = [im for p in group for im in render(rgb(p,"blank"),p["word"])]
            tensor = processor(images=ims,return_tensors="pt").pixel_values.to(args.device)
            feats = F.normalize(model.get_image_features(pixel_values=tensor),dim=-1)
            feats = feats.cpu().numpy().astype(np.float64).reshape(len(group),3,-1)
            assert np.isfinite(feats).all()
            for scene, feat in zip(group,feats):
                obj, word = scene["object"],scene["word"]
                v = feat @ (wordvec[obj] - wordvec[word])
                assert not (v==0).any()
                _, size, digest = glyphs(word)
                result.append(dict(dataset=ds, model=key, uid=scene["uid"], object=obj, word=word,
                                   font_size=size, patch_sha256=digest, **dict(zip(ROLES,v))))
            if i%(args.batch*50)==0 or i+len(group)==len(cases):
                print(key,ds,i+len(group),"/",len(cases),f"{time.monotonic()-begin:.1f}s",flush=True)
    write_rows(result, args.results / ("card_"+key+".csv.gz"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--only", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()
    torch.manual_seed(1701)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print("Font SHA-256",sha256(FONT.read_bytes()).hexdigest(),flush=True)
    data = {ds: [{k:v for k,v in r.items() if k in ("blank","uid","object","word")}
                 for r in load(args.cache,ds)] for ds in DATASETS}
    for key in args.only:
        run(args,key,data)
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

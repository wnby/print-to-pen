"""Rebuild the aspect-preserving images independently of fit_pixels and fit_infer."""
import argparse
from fractions import Fraction
from pathlib import Path
from math import floor
import io

import numpy as np
from PIL import Image

from verify_writer_inputs import (ROOT, SPEC, cvl_directory, digest, photos, printed,
                                  read, scanned)


def fitted(blob,word):
    area=printed(word)[1]
    original,m=scanned(blob,area)
    a,b=m["x1"]-m["x0"],m["y1"]-m["y0"]
    w,h=area[2]-area[0],area[3]-area[1]
    scale=min(Fraction(w,a),Fraction(h,b))
    x,y=(max(1,floor(scale*length+Fraction(1,2))) for length in (a,b))
    l,t=(area[j]+(maxsize-val)//2 for j,(maxsize,val) in enumerate(((w,x),(h,y))))
    with Image.open(io.BytesIO(blob)) as img:
        pixels=np.array(img.convert("L"))[m["y0"]:m["y1"],m["x0"]:m["x1"]]
    if m["q01"]<m["q90"]:
        pixels=np.clip(np.floor(340*(pixels.astype(float)-m["q01"])/(m["q90"]-m["q01"])+.5),0,255)
    bits=Image.fromarray(pixels.astype("uint8")).resize((x,y), Image.Resampling.LANCZOS)
    card=np.full(original.shape,255,np.uint8)
    card[t:t+y,l:l+x]=np.asarray(bits)[:,:,None]
    return card,dict(scan_sha256=digest(blob),box_sha256=digest(original),patch_sha256=digest(card),
                     scan_w=a,scan_h=b,box_w=w,box_h=h,x=l,y=t,width=x,height=y,
                     stretch=w*b/(h*a),area_fraction=x*y/(w*h),identical=int(np.array_equal(card,original)))


def verify(cache,out):
    members=list(read(out/"writer_members.csv"))
    ids=cvl_directory(cache,members)
    scenes=list(read(out/"writer_scenes.csv"))
    ledger={(r["writer"],r["word"]):r for r in read(out/"fit_patches.csv")}
    patches={}
    for ob in members:
        pair=ob["writer"],ob["word"]
        image,meta=fitted((cache/"crops"/Path(ob["member"]).name).read_bytes(),pair[1])
        assert ledger.pop(pair)==dict(writer=pair[0],word=pair[1],**{k:str(v) for k,v in meta.items()})
        patches[pair]=image
    assert len(patches)==len(members)==384 and not ledger
    images={(r["uid"],r["writer"]):r["sha256"] for r in read(out/"fit_composites.csv.gz")}
    assert len(images)==36864
    for row,src in photos(cache,scenes):
        with Image.open(io.BytesIO(src)) as im:
            w,h=im.size
            a,b=(round(Fraction(512*side,max(w,h))) for side in (w,h))
            obj=im.convert("RGB").resize((a,b),Image.Resampling.LANCZOS)
        bg=np.full((512,512,3),255,np.uint8)
        x,y=(512-a)//2,(512-b)//2
        bg[y:y+b,x:x+a]=np.asarray(obj)
        for writer in ids:
            bg[352:442,128:384]=patches[(writer,row["word"])]
            assert images.pop((row["uid"],writer))==digest(bg)
    assert not images
    print("Checked 384 aspect-preserving patches and all 36,864 input digests.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--writer-cache",type=Path,default=Path("writer-cache"))
    p.add_argument("--results",type=Path,default=ROOT/"results")
    if not __debug__:
        p.error("Run with assertions enabled")
    args=p.parse_args()
    verify(args.writer_cache,args.results)

"""Check the four paired illustrations against both input ledgers.

CVL word regions by Kleber, Fiel, Diem and Sablatnig, CC BY-NC 4.0.
https://zenodo.org/records/1492267 . The contrast, trim, scale and position
are identical to those used when scoring the corresponding photographs.
"""
import argparse
import csv
from pathlib import Path

from PIL import Image

from fit_pixels import fit_patch
from writer_pixels import cards, validate_font
from writer_sources import require, digest


def strip(root,cache):
    validate_font()
    with (root/"writer_members.csv").open(encoding="utf8",newline="") as f:
        scans=[r for r in csv.DictReader(f) if r["word"]=="paper"][:4]
    with (root/"fit_patches.csv").open(encoding="utf8",newline="") as f:
        observations={r["writer"]:r for r in csv.DictReader(f) if r["word"]=="paper"}
    require([r["writer"] for r in scans]==["0052","0053","0057","0058"],"Illustration order")
    _,_,(l,t,r,b)=cards("paper")
    window=(l-6,t-4,r+6,b+4)
    w,h=r-l+12,b-t+8
    result=Image.new("RGB",(w,h*4),"white")
    for i,row in enumerate(scans):
        image=cache/"crops"/Path(row["member"]).name
        patch,meta=fit_patch(image.read_bytes(),row["word"])
        ref=observations[row["writer"]]
        require(all(ref[k]==str(v) for k,v in meta.items()),"Illustration differs from input ledger")
        require(digest(patch.tobytes())==ref["patch_sha256"],"Wrong pixels")
        result.paste(patch.crop(window),(0,i*h))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--writer-cache",type=Path,default=Path("writer-cache"))
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--out",type=Path,default=Path("assets/fit-strips.png"))
    p.add_argument("--verify",action="store_true")
    opts=p.parse_args()
    img=strip(opts.results,opts.writer_cache)
    if opts.verify:
        with Image.open(opts.out) as ref:
            require(img.size==ref.size and img.mode==ref.mode and img.tobytes()==ref.tobytes(),"Rendered strips")
    else:
        img.save(opts.out)
    print(img.size,digest(img.tobytes()))

"""Make a small, fixed illustration from the first four CVL test writers.

Crops from Kleber, Fiel, Diem and Sablatnig. CVL as distributed under
CC BY-NC 4.0 at https://zenodo.org/records/1492267 . Display derivatives
use the same contrast, trim, size and placement as the scored test inputs.
"""
import argparse
import csv
from pathlib import Path

from PIL import Image

from writer_pixels import cards, ink_patch, validate_font
from writer_sources import digest, require


def strip(root,cache):
    validate_font()
    with (root/"writer_members.csv").open(encoding="utf8",newline="") as f:
        members=[r for r in csv.DictReader(f) if r["word"]=="paper"]
    with (root/"writer_patches.csv").open(encoding="utf8",newline="") as f:
        ledger={(r["writer"],r["word"]):r for r in csv.DictReader(f)}
    word="paper"
    _,printed,(left,top,right,bottom)=cards(word)
    show=members[:4]
    require([r["writer"] for r in show]==["0052","0053","0057","0058"],"Illustration order")
    area=(left-6,top-4,right+6,bottom+4)
    cards_to_show=[printed]
    for row in show:
        file=cache/"crops"/Path(row["member"]).name
        ink,meta=ink_patch(file.read_bytes(),word)
        actual=ledger[row["writer"],word]
        require(all(actual[k]==str(v) for k,v in meta.items()),"Illustrated patch differs from the scored patch")
        require(actual["patch_sha256"]==digest(ink.tobytes()),"Patch digest")
        cards_to_show.append(ink)
    w,h=area[2]-area[0],area[3]-area[1]
    merged=Image.new("RGB",(w,5*h),"white")
    for i,img in enumerate(cards_to_show):
        merged.paste(img.crop(area),(0,i*h))
    return merged


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--writer-cache",type=Path,default=Path("writer-cache"))
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--out",type=Path,default=Path("assets/writer-strips.png"))
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    img=strip(args.results,args.writer_cache)
    if args.verify:
        with Image.open(args.out) as ref:
            require(img.size==ref.size and img.mode==ref.mode and img.tobytes()==ref.tobytes(),"Illustration")
    else:
        img.save(args.out)
    print(img.size,digest(img.tobytes()))

"""Make one contact sheet of the measured CLIP B/32 input pixels.

Noncommercial scientific display of four SCAM triplets, credited in the
explorer and DATA.md. These are the square arrays before normalization.
"""
import argparse
from pathlib import Path
from PIL import Image

from paired_data import load, rgb

EXAMPLES=("scam_0443","scam_0772","scam_0660","scam_0076")
ROLES=("blank","print","hand")


def write(cache,dest):
    rows={r["uid"]:r for r in load(cache,"scam") if r["uid"] in EXAMPLES}
    chart=Image.new("RGB",(224*3,224*len(EXAMPLES)))
    for i,uid in enumerate(EXAMPLES):
        for j,role in enumerate(ROLES):
            img=rgb(rows[uid],role)
            assert img.size==(512,512) and img.mode=="RGB"
            resized=img.resize((224,224),Image.Resampling.BICUBIC)
            chart.paste(resized,(224*j,224*i))
    dest.parent.mkdir(exist_ok=True,parents=True)
    chart.save(dest,"PNG",optimize=True)
    print("Four rows of measured inputs",chart.size)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("assets/inputs.png"))
    args=p.parse_args()
    write(args.cache,args.out)

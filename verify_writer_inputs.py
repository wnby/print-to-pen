"""Rebuild all writer-panel input images from the original public bytes.

An independent implementation using the standard ZIP layout constants, a
separate font layout, and NumPy for quantiles and ink extents. No model,
handwriting or predictions are needed to test the --design stage.
"""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
from hashlib import sha256
import io
import itertools
import json
from pathlib import Path
import struct
import tarfile
import zipfile
import zlib

import matplotlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont


ROOT=Path(__file__).resolve().parent
SPEC=json.loads((ROOT/"writer_sources.json").read_bytes())


def read(path):
    with (gzip.open if path.suffix==".gz" else open)(path,"rt",encoding="utf8",newline="") as f:
        yield from csv.DictReader(f)


def digest(v):
    return sha256(v).hexdigest()


def cvl_directory(cache,parts):
    data=(cache/"cvl-directory.bin").read_bytes()
    assert len(data)==SPEC["cvl"]["directory_bytes"]
    assert digest(data)==SPEC["cvl"]["directory_sha256"]
    words=SPEC["cvl"]["words"].split()
    source=defaultdict(dict)
    at=0
    while at+zipfile.sizeCentralDir<=len(data):
        c=struct.unpack_from(zipfile.structCentralDir,data,at)
        assert c[0]==zipfile.stringCentralDir
        at+=zipfile.sizeCentralDir
        if at+sum(c[12:15])>len(data):
            break
        name=data[at:at+c[12]].decode("cp437")
        at+=sum(c[12:15])
        if not name.startswith("cvl-database-1-1/testset/words/") or not name.endswith(".tif"):
            continue
        who,stem=name.split("/")[-2:]
        bits=stem[:-4].split("-",4)
        if len(bits)!=5 or bits[-1] not in words:
            continue
        assert bits[0]==who and c[6]==8
        source[who][tuple(int(t) for t in bits[1:4])]=(bits[-1],name,c)
    offers={}
    for who in sorted(source):
        selected={}
        for k in sorted(source[who]):
            word,name,c=source[who][k]
            selected.setdefault(word,(name,c))
        if set(selected)==set(words):
            offers[who]=selected
        if len(offers)==32:
            break
    assert len(offers)==32 and list(itertools.product(offers,words))==[(r["writer"],r["word"]) for r in parts]
    for r in parts:
        file,c=offers[r["writer"]][r["word"]]
        assert r["member"]==file and c[9]==int(r["crc32"],16)
        assert (c[10],c[11],c[-1])==tuple(int(r[k]) for k in ("packed","size","offset"))
        assert int(r["length"])==c[10]+zipfile.sizeFileHeader+len(file)
    return list(offers)


def photos(cache,scenes):
    """Check sampling and object bytes without importing the study's loader."""
    release=cache/"caltech-101.zip"
    assert digest(release.read_bytes())==SPEC["caltech"]["sha256"]
    members={}
    with zipfile.ZipFile(release) as z:
        raw=z.read("caltech-101/101_ObjectCategories.tar.gz")
    with tarfile.open(mode="r:gz",fileobj=io.BytesIO(raw)) as t:
        for m in t:
            if m.name.lower().endswith(".jpg") and m.name.split("/")[-2] in SPEC["caltech"]["classes"].split():
                members[m.name]=t.extractfile(m).read()
    files=sorted(members,key=lambda k:digest(("print-to-pen/writer-v1/"+k).encode()))
    used=set()
    selected=[]
    for obj in SPEC["caltech"]["classes"].split():
        count=0
        for filename in files:
            if filename.split("/")[-2]!=obj or count>=36:
                continue
            sha=digest(members[filename])
            if sha not in used:
                used.add(sha)
                selected.append((filename,obj,sha))
                count+=1
        assert count==36
    assert len(scenes)==len(used)==1152
    for j,(r,(member,label,sha)) in enumerate(zip(scenes,selected)):
        assert r["member"]==member and r["sha256"]==sha and r["uid"]==f"cw_{j+1:04d}"
        assert r["object"]==("airplane" if label=="airplanes" else label.replace("_"," "))
        assert r["word"]==SPEC["cvl"]["words"].split()[j%12] and int(r["replicate"])==1+(j%36)//12
        yield r,members[member]


def printed(word):
    font=Path(matplotlib.get_data_path())/"fonts/ttf/DejaVuSans.ttf"
    assert digest(font.read_bytes())==SPEC["font_sha256"]
    image=Image.new("L",(256,90),255)
    for px in reversed(range(1,49)):
        f=ImageFont.truetype(str(font),px,layout_engine=ImageFont.Layout.BASIC)
        l,t,r,b=f.getbbox(word)
        if r-l<=236 and b-t<=70:
            break
    ImageDraw.Draw(image).text(((256-(r+l))//2,(90-(b+t))//2),word,font=f,fill=0)
    tx=np.asarray(image)
    y,x=np.nonzero(tx!=255)
    return np.repeat(tx[:,:,None],3,axis=2), tuple(int(z) for z in (x.min(),y.min(),x.max()+1,y.max()+1))


def scanned(blob,area):
    with Image.open(io.BytesIO(blob)) as im:
        arr=np.array(im.convert("L")).astype(np.int64)
    h,w=arr.shape
    q01,q90=map(int,np.quantile(arr,[.01,.90],method="lower"))
    if q90>q01:
        scaled=340*(arr-q01)/(q90-q01)
        arr=np.clip(np.floor(scaled+.5),0,255).astype(np.int64)
    dark=255-arr
    assert dark.sum()>0
    def bounds(v):
        tol=int(dark.sum())//400
        return (int(np.searchsorted(v.cumsum(),tol,side="right")),
                len(v)-int(np.searchsorted(v[::-1].cumsum(),tol,side="right")))
    x0,x1=bounds(dark.sum(axis=0))
    y0,y1=bounds(dark.sum(axis=1))
    ink=Image.fromarray(arr[y0:y1,x0:x1].astype("uint8"))
    left,top,right,bottom=area
    card=np.full((90,256,3),255,dtype="uint8")
    card[top:bottom,left:right,:]=np.asarray(ink.resize((right-left,bottom-top),Image.Resampling.LANCZOS))[:,:,None]
    meta=dict(q01=q01,q90=q90,width=w,height=h,x0=x0,x1=x1,y0=y0,y1=y1,
              left=left,right=right,top=top,bottom=bottom,scan_sha256=digest(blob),patch_sha256=digest(card))
    return card,meta


def ink_inputs(out,cache,parts,templates):
    ledger={(r["writer"],r["word"]):r for r in read(out/"writer_patches.csv")}
    patches={}
    for m in parts:
        key=m["writer"],m["word"]
        raw=(cache/"crops"/Path(m["member"]).name).read_bytes()
        assert len(raw)==int(m["size"]) and zlib.crc32(raw)==int(m["crc32"],16)
        card,info=scanned(raw,templates[m["word"]][1])
        assert ledger.pop(key)==dict(writer=key[0],word=key[1],**{k:str(v) for k,v in info.items()})
        patches[key]=card
    assert not ledger and len(patches)==384
    return patches


def rebuild(cache,out,stage):
    parts=list(read(out/"writer_members.csv"))
    writers=cvl_directory(cache,parts)
    print("Verified the earliest 32 complete writers and every member choice without opening a word file.")
    scenes=list(read(out/"writer_scenes.csv"))
    templates={word:printed(word) for word in SPEC["cvl"]["words"].split()}
    if stage!="design":
        views={r["uid"]:r for r in read(out/"writer_views.csv")}
    if stage=="all":
        patches=ink_inputs(out,cache,parts,templates)
        checks={(r["uid"],r["writer"]):r["sha256"] for r in read(out/"writer_composites.csv.gz")}
    raw_ids=set()
    rendered=set()
    for r,blob in photos(cache,scenes):
        uid=r["uid"]
        with Image.open(io.BytesIO(blob)) as im:
            color=im.convert("RGB")
            raw_ids.add(digest(color.tobytes()))
            w,h=color.size
            a,b=round(512*w/max(w,h)),round(512*h/max(w,h))
            scale=np.asarray(color.resize((a,b),Image.Resampling.LANCZOS))
        frame=np.full((512,512,3),255,dtype="uint8")
        x0,y0=(512-a)//2,(512-b)//2
        frame[y0:y0+b,x0:x0+a]=scale
        slab=frame[352:442,128:384]
        slab[:]=255
        blank=digest(frame)
        slab[:]=templates[r["word"]][0]
        proof=digest(frame)
        if stage!="design":
            assert views.pop(uid)==dict(uid=uid,blank_sha256=blank,print_sha256=proof)
        rendered.update([blank,proof])
        if stage=="all":
            for author in writers:
                slab[:]=patches[author,r["word"]]
                assert checks.pop((uid,author))==digest(frame),(uid,author)
    assert len(raw_ids)==1152 and len(rendered)==2304
    print("Verified all assignments and distinct decoded source images. Rebuilt",len(rendered),"endpoints.")
    if stage!="design":
        assert not views
    if stage=="all":
        assert not checks
        print("Matched 384 normalized ink patches and every one of the 36,864 composite RGB digests.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--writer-cache",type=Path,default=Path("writer-cache"))
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--stage",choices=("design","issue","all"),default="all")
    if not __debug__:
        p.error("Run with assertions enabled")
    args=p.parse_args()
    rebuild(args.writer_cache,args.results,args.stage)

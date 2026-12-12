"""Freeze new image and crop identities and choose per-model rules on the old panel."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import json
import re
import struct
import tarfile
import zipfile

from writer_sources import (CAL,CVL,LOCAL_ZIP,CLASSES,WORDS,background_sources,
                            csv_bytes,digest,stamp,require,request,crop_bytes,blocks,validate_full)

DIRECTORY = "cvl-meta-v2.bin"
SIZE = 8_192_000
HASH = "ef4cc4ef3995aec7deed87ad6d436636821e6a0950294ec2232131baaf42af61"
CATEGORIES = ("Leopards bass brontosaurus crayfish emu gerenuk ibis llama mayfly nautilus octopus okapi "
              "platypus rhino rooster starfish barrel binocular bonsai ceiling_fan ferry gramophone headphone "
              "laptop mandolin metronome pagoda pizza scissors stapler strawberry wheelchair").split()
ALIASES = {"Leopards":"leopard","headphone":"headphones","binocular":"binoculars"}
TOKENS = "sheet figures surface edges country fortune passage Vienna University Technology speed builder".split()
PEOPLE = [f"{i:04d}" for i in range(182,214)]
MODELS = ("b32","b16","l14","laion","siglip","siglip2")
POLICIES = ("blank","first","print","tier")
SALT = "print-to-pen/writer-v2/"
PREVIOUS = ("writer_scenes.csv","writer_members.csv","fit_cost.csv","fit_summary.csv")
DESIGN = ("second_scenes.csv","second_members.csv","second_choice.csv")


def read(root, name):
    with (root/name).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def signature(root, names):
    return {n:digest((root/n).read_bytes()) for n in names}


def choose(source):
    """Choices use w=32 and the arithmetic mean of the Box and Fit recalls."""
    rates = {}
    for r in read(source,"fit_cost.csv"):
        if int(r["w"])==32:
            k = r["model"],r["rule"],r["render"]
            require(k not in rates and r["unused"]=="0", "Cost row")
            rates[k] = float(r["recall"])
    for r in read(source,"fit_summary.csv"):
        if r["group"]=="all":
            for view in ("box","fit"):
                require(rates[r["model"],"print",view]==float(r[view+"_print"]), "Shared Print")
                rates[r["model"],"tier",view] = float(r[view+"_tier"])
    require(len(rates)==48 and all(0<=v<=1 for v in rates.values()),"Rates")
    result=[]
    for m in MODELS:
        values={q:[rates[m,q,v] for v in ("box","fit")] for q in POLICIES}
        winner=max(POLICIES,key=lambda q:sum(values[q]))
        for q,(a,b) in values.items():
            result.append(dict(model=m,rule=q,box=a,fit=b,mean=(a+b)/2,chosen=int(q==winner)))
    return result


def choose_photos(cache, source):
    used={r["sha256"] for r in read(source,"writer_scenes.csv")}
    require(len(used)==1152 and not set(CLASSES).intersection(CATEGORIES), "First background panel")
    archive=cache/"caltech-101.zip"
    validate_full(archive,CAL)
    groups=defaultdict(dict)
    with zipfile.ZipFile(archive) as z, z.open("caltech-101/101_ObjectCategories.tar.gz") as f:
        with tarfile.open(fileobj=f,mode="r|gz") as tar:
            for item in tar:
                parts=item.name.split("/")
                if len(parts)!=3 or parts[1] not in CATEGORIES or not item.name.endswith(".jpg"):
                    continue
                require(item.isfile() and 0<item.size<10**7 and parts[0]=="101_ObjectCategories",
                        "Bad member")
                category=groups[parts[1]]
                require(item.name not in category, "Duplicate name")
                category[item.name]=tar.extractfile(item).read()
    rows,photos=[],{}
    for label in CATEGORIES:
        obj=ALIASES.get(label,label.replace("_"," "))
        count=0
        for member in sorted(groups[label],key=lambda m:(digest((SALT+m).encode()),m)):
            content=groups[label][member]
            sha=digest(content)
            if sha in used:
                continue
            used.add(sha)
            uid=f"cp_{len(rows)+1:04d}"
            rows.append(dict(uid=uid,object=obj,word=TOKENS[count%12],replicate=1+count//12,
                             member=member,sha256=sha))
            photos[uid]=content
            count+=1
            if count==24:
                break
        require(count==24, "Unique images per class")
    require(len(photos)==768 and len(used)==1920,"Photo count")
    return rows, photos


def metadata(cache,fetch=False,curl=False):
    path=cache/DIRECTORY
    if not path.exists():
        start=CVL["directory_start"]
        if (cache/LOCAL_ZIP).exists():
            with (cache/LOCAL_ZIP).open("rb") as f:
                f.seek(start)
                block=f.read(SIZE)
        elif fetch:
            block=request(CVL["url"],start,start+SIZE,CVL["size"],curl)
        else:
            raise FileNotFoundError(path)
        require(digest(block)==HASH,"Directory segment")
        path.write_bytes(block)
    raw=path.read_bytes()
    require(digest(raw)==HASH and digest(raw[:CVL["directory_bytes"]])==CVL["directory_sha256"],
            "CVL directory hashes")
    return raw


def selected_members(raw,source):
    """Parse only a central-directory segment. No compressed images are read."""
    previous=read(source,"writer_members.csv")
    require(not (set(PEOPLE)&{r["writer"] for r in previous}) and not (set(TOKENS)&set(WORDS)),
            "Repeated writer or word")
    header=struct.Struct("<4s6H3L5H2L")
    pattern=re.compile(r"cvl-database-1-1/testset/words/([0-9]{4})/\1-(\d+)-(\d+)-(\d+)-([a-zA-Z]+)\.tif")
    seen=[]
    choices=defaultdict(list)
    begin=0
    while begin+header.size<=len(raw):
        z=header.unpack_from(raw,begin)
        require(z[0]==b"PK\x01\x02","ZIP entry")
        begin+=header.size
        end=begin+sum(z[10:13])
        if end>len(raw):
            break
        name=raw[begin:begin+z[10]].decode("ascii","replace")
        begin=end
        match=pattern.fullmatch(name)
        if match is None:
            continue
        w,t,l,i,word=match.groups()
        if not seen or w!=seen[-1]:
            seen.append(w)
        if w in PEOPLE and word in TOKENS:
            require(z[3:5]==(0,8),"ZIP format")
            item=dict(writer=w,word=word,member=name,offset=z[-1],length=30+len(name)+z[8],
                      packed=z[8],size=z[9],crc32=f"{z[7]:08x}")
            choices[w,word].append(((int(t),int(l),int(i)),item))
    require(seen==sorted(set(seen)) and set(PEOPLE)<=set(seen[:-1]) and len(choices)==384,
            "Incomplete writer sets")
    crops=[min(choices[w,word],key=lambda p:p[0])[1] for w in PEOPLE for word in TOKENS]
    require(min(x["offset"] for x in crops) > max(int(x["offset"])+int(x["length"]) for x in previous),
            "New crop requests must follow the first ranges")
    return crops


def load_design(cache,root,source,write=False):
    scenes,photos=choose_photos(cache,source)
    crops=selected_members(metadata(cache),source)
    choices=choose(source)
    for name,rows in zip(DESIGN,(scenes,crops,choices)):
        path=root/name
        if write:
            root.mkdir(parents=True,exist_ok=True)
            with path.open("xb") as f:
                f.write(csv_bytes(rows))
        require(path.read_bytes()==csv_bytes(rows),name)
    return scenes,photos,crops,choices


def ink(cache,root,crops,fetch,curl):
    dest=root/"second_ink.json"
    rank=root/"second_ranks.csv.gz"
    issue=root/"second_issue.json"
    issued=json.loads(issue.read_bytes())
    require(issued["design"]==signature(root,DESIGN) and digest(rank.read_bytes())==issued["ranks_sha256"],
            "Advance choices")
    require(not dest.exists(),"Use a separate empty output for a new measurement")
    start=stamp()
    data=crop_bytes(cache,crops,fetch,curl)
    record=dict(start_utc=start,end_utc=stamp(),ranks_sha256=issued["ranks_sha256"],
                issue_sha256=digest(issue.read_bytes()),directory_sha256=HASH,
                ranges=[[a,b,len(v)] for a,b,v in blocks(crops)],
                scans={w+"/"+t:digest(raw) for (w,t),raw in sorted(data.items())})
    dest.write_bytes((json.dumps(record,indent=2)+"\n").encode())
    print("Verified",len(data),"scans,",len(record["ranges"]),"archive ranges.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","verify","ink"))
    parser.add_argument("--writer-cache",type=Path,default=Path("writer-cache"))
    parser.add_argument("--results",type=Path,default=Path("results"))
    parser.add_argument("--source",type=Path,default=Path("results"),help="First panel ledgers")
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--curl",action="store_true")
    opts=parser.parse_args()
    cache=opts.writer_cache
    if opts.phase=="prepare":
        background_sources(cache,opts.fetch,opts.curl)
        metadata(cache,opts.fetch,opts.curl)
    scenes,_,crops,choices=load_design(cache,opts.results,opts.source,write=opts.phase=="prepare")
    print(len(scenes),"new photographs,",len(crops),"new word entries,",len(blocks(crops)),"ranges")
    print({x["model"]:x["rule"] for x in choices if x["chosen"]})
    if opts.phase=="ink":
        ink(cache,opts.results,crops,opts.fetch,opts.curl)

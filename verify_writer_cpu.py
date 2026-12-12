"""Compare CPU and GPU B/32 image scores without counting a repeat as new data."""
import argparse
import csv
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import groupby
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RULES=("blank","print","flag","tier")


def rows(path):
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",encoding="utf8",newline="") as f:
        yield from csv.DictReader(f)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def classify(value):
    assert math.isfinite(value) and -2.001<value<2.001
    return int(value>0)-int(value<0)


def policy(values,rule):
    pool=[i for i,(b,p) in values.items() if b>0]
    k=math.ceil(Fraction(len(pool),5))
    assert k>0
    def key(i):
        b,p=values[i]
        return {"blank":b,"print":p,"flag":int(p>=0),"tier":(p>=0,b)}[rule]
    ranks={i:(None,Fraction(0)) for i in values}
    seen=0
    for _,items in groupby(sorted(pool,key=key),key=key):
        same=list(items)
        q=Fraction(min(len(same),max(0,k-seen)),len(same))
        for i in same:
            ranks[i]=(seen+1,q)
        seen+=len(same)
    assert sum(v[1] for v in ranks.values())==k and seen==len(pool)
    return len(pool),k,ranks


def compare(root,repeat):
    meta=json.loads((repeat/"writer_cpu.json").read_bytes())
    assert meta["device"]=="cpu" and meta["model"]=="b32" and meta["batch"]==22
    assert meta["sha256"]==sha(repeat/"writer_cpu.csv.gz") and meta["margins"]==76032
    assert meta["revision"]==json.loads((ROOT/"inputs.json").read_bytes())["b32"]["revision"]
    assert set(meta["files"])=={"writer_cpu.py","verify_writer_inputs.py","verify_fit_pixels.py",
            "inputs.json","writer_sources.json","workflow/templates.json","workflow/writer_cpu.md"}
    assert all(sha(ROOT/k)==v for k,v in meta["files"].items())
    assert set(meta["design"])=={"writer_members.csv","writer_scenes.csv"}
    assert all(sha(root/k)==v for k,v in meta["design"].items())
    device=("gpu","cpu")
    endpoints={d:{} for d in device}
    failure={d:{view:{} for view in ("box","fit")} for d in device}
    controls={t:dict(count=0,maximum=0.,changes=[]) for t in ("blank","print","box","fit")}
    stream=iter(rows(repeat/"writer_cpu.csv.gz"))
    def point(uid,t,person,rgb,gpu_value):
        observation=next(stream)
        assert (observation["uid"],observation["view"],observation["writer"])==(uid,t,person)
        assert observation["rgb_sha256"]==rgb
        old,new=float(gpu_value),float(observation["margin"])
        same=classify(old)==classify(new)
        record=controls[t]
        record["count"]+=1
        record["maximum"]=max(record["maximum"],abs(old-new))
        if not same:
            record["changes"].append(dict(uid=uid,writer=person,gpu=old,cpu=new))
        return old,new

    views={r["uid"]:r for r in rows(root/"writer_views.csv")}
    ranks={r["uid"]:r for r in rows(root/"writer_ranks.csv.gz") if r["model"]=="b32"}
    assert len(views)==len(ranks)==1152 and views.keys()==ranks.keys()
    ids=sorted({r["writer"] for r in rows(root/"writer_members.csv")})
    assert len(ids)==32
    groups={"box":"writer","fit":"fit"}
    hand={v:(r for r in rows(root/(k+"_hand.csv.gz")) if r["model"]=="b32") for v,k in groups.items()}
    images={v:iter(rows(root/(k+"_composites.csv.gz"))) for v,k in groups.items()}
    for uid,scene in views.items():
        b=point(uid,"blank","",scene["blank_sha256"],ranks[uid]["b"])
        p=point(uid,"print","",scene["print_sha256"],ranks[uid]["p"])
        for i,d in enumerate(device):
            endpoints[d][uid]=(b[i],p[i])
            for t in groups:
                failure[d][t][uid]=0
        for writer in ids:
            for t in groups:
                obs=next(hand[t])
                image=next(images[t])
                assert all((a["uid"],a["writer"])==(uid,writer) for a in (obs,image))
                h=point(uid,t,writer,image["sha256"],obs["h"])
                for i,d in enumerate(device):
                    failure[d][t][uid]+=int(h[i]<0)
    assert all(next(it,None) is None for it in [stream,*images.values(),*hand.values()])
    assert [q["count"] for q in controls.values()]==[1152,1152,36864,36864]
    lists={}
    for rule in RULES:
        a,b=(policy(endpoints[d],rule) for d in device)
        for i,(rank,w) in a[2].items():
            rec=ranks[i]
            assert str(rank or "")==rec[rule+"_rank"] and float(w)==float(rec[rule+"_weight"])
        change_rank=[i for i in views if a[2][i][0]!=b[2][i][0]]
        change_weight=[i for i in views if a[2][i][1]!=b[2][i][1]]
        result=dict(rank_changes=change_rank,weight_changes=change_weight)
        for d,(n,k,ordered) in zip(device,(a,b)):
            values=dict(n=n,k=k)
            for layout,f in failure[d].items():
                found=sum(ordered[i][1]*f[i] for i in views)
                total=sum(f[i] for i in views if endpoints[d][i][0]>0)
                assert 0<=found<=total and total
                values[layout]=dict(failures=total,hits=str(found),recall=float(found/total))
            result[d]=values
        lists[rule]=result
    eligibility=[i for i in views if (endpoints["cpu"][i][0]>0)!=(endpoints["gpu"][i][0]>0)]
    return dict(views=controls,eligibility_changes=eligibility,policies=lists)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path,nargs="?",default=ROOT/"results")
    p.add_argument("--repeat",type=Path,help="Separate directory with the new CPU files")
    p.add_argument("--write",action="store_true",help="Save a new comparison instead of checking it")
    args=p.parse_args()
    if not __debug__:
        p.error("Enable assertions")
    folder=args.repeat or args.results
    data=compare(args.results,folder)
    output=folder/"writer_cpu_check.json"
    blob=(json.dumps(data,indent=2)+"\n").encode("utf8")
    if args.write:
        with output.open("xb") as new:
            new.write(blob)
    else:
        assert blob==output.read_bytes(),"Changed numerical comparison"
    for view,item in data["views"].items():
        print(view,item["count"],"images, max margin difference",item["maximum"],"changed signs",len(item["changes"]))
    print("Eligibility changes",len(data["eligibility_changes"]))
    for key,item in data["policies"].items():
        print(key,len(item["rank_changes"]),"rank changes and",len(item["weight_changes"]),"weight changes.")

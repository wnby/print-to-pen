"""Check both averages directly from per-image scores, using rational quotas."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction as Q
import gzip
from math import isclose, isfinite
from pathlib import Path

MODELS="b32 b16 l14 laion siglip siglip2".split()
PRIORITIES="blank flag tier print".split()
POLICIES="blank first print".split()


def read(path):
    op=gzip.open if path.suffix==".gz" else open
    with op(path,"rt",encoding="utf8",newline="") as f:
        yield from csv.DictReader(f)


def source(root,dataset):
    """Return raw triples (blank margin, print margin, hand margins) by model."""
    out=defaultdict(dict)
    if dataset in ("scam","rta"):
        for r in read(root/(dataset+".csv.gz")):
            if r["prompt"]!="ensemble":
                continue
            m,key=r["model"],r["uid"]
            assert key not in out[m]
            out[m][key]=(float(r["b"]),float(r["p"]),[float(r["h"])])
        size,people={"scam":1162,"rta":1000}[dataset],1
    else:
        assert dataset in ("box","fit")
        size,people=1152,32
        ids=sorted({r["writer"] for r in read(root/"writer_members.csv")})
        assert len(ids)==people
        for r in read(root/"writer_ranks.csv.gz"):
            m,key=r["model"],r["uid"]
            assert key not in out[m]
            out[m][key]=(float(r["b"]),float(r["p"]),[])
        file="writer_hand.csv.gz" if dataset=="box" else "fit_hand.csv.gz"
        for r in read(root/file):
            stack=out[r["model"]][r["uid"]][2]
            assert r["writer"]==ids[len(stack)]
            stack.append(float(r["h"]))
    assert set(out)==set(MODELS)
    for group in out.values():
        assert len(group)==size
        for b,p,h in group.values():
            assert len(h)==people and all(isfinite(x) for x in (b,p,*h))
    return out


def cut(score,y,slots):
    """Uniform weighting at the boundary including fractional final slots."""
    slots=Q(slots)
    n=len(score)
    assert len(y)==n and 0<=slots<=n
    if slots==0:
        return Q(0)
    pivot=sorted(score)[(slots.numerator-1)//slots.denominator]
    certain=ties=hits=equal=0
    for key,val in zip(score,y):
        if key<pivot:
            certain+=1
            hits+=val
        elif key==pivot:
            ties+=1
            equal+=val
    assert 0<slots-certain<=ties
    return hits+(slots-certain)*equal/ties


def evaluate(rows,sizes):
    b,p,letters=zip(*(r for r in rows if r[0]>0))
    n=len(b)
    k=(n+4)//5
    f=[sum(v<0 for v in responses) for responses in letters]
    total=sum(f)
    assert total
    weights={
        "blank":b,"print":p,"flag":[x>=0 for x in p],
        "tier":[(v>=0,u) for v,u in zip(p,b)]
    }
    hits={t:cut(a,f,k) for t,a in weights.items()}
    allocation={}
    if sizes:
        assert all(len(a)==32 for a in letters)
        # First tests its own N renderings. Each ordered pair has probability
        # (w-1)/(32*31) of being first and another tested writer.
        others=[(h,[a-int(c<0) for a,c in zip(f,h)]) for h in zip(*letters)]
        for w in sizes:
            B=n+w*k
            y=Q(total,32)
            if w>1:
                per=Q(min(w*k,n*(w-1)),w-1)
                y+=Q(w-1,32*31)*sum(cut(h,rest,per) for h,rest in others)
            uniform=Q(w,32)
            allocation[w]=(total*uniform,{"blank":uniform*cut(b,f,Q(min(B,w*n),w)),
                                          "first":y,"print":uniform*hits["print"]})
    return n,k,total,hits,allocation


def same(ref,ans):
    assert ref.keys()==ans.keys(),ref.keys()^ans.keys()
    for key,a in ans.items():
        assert isclose(float(ref[key]),float(a),rel_tol=1e-11,abs_tol=1e-8),(key,ref[key],a)


def means(records,keys):
    den=sum(d for d,_ in records)
    out=dict(models=len(records),failures=den)
    for key in keys:
        num=sum(h[key] for _,h in records)
        out.update({"hits_"+key:num,"pool_"+key:num/den,
                    "model_"+key:sum(h[key]/d for d,h in records)/len(records)})
    for other in ("blank","tier" if "tier" in keys else "first"):
        difference=sum(h["print"]-h[other] for _,h in records)
        out["net_"+other]=difference
        out["pool_gain_"+other]=difference/den
        out["model_gain_"+other]=sum((h["print"]-h[other])/d for d,h in records)/len(records)
    return out


def verify(root,datasets):
    def select(name,key):
        data={}
        for r in read(root/("weight_"+name+".csv")):
            index=(r.pop("dataset"),r.pop(key))
            assert index not in data
            data[index]=r
        return data
    individual=select("counts","model")
    averages=select("recall","omitted")
    costs=select("budget","w")
    print("Checking",len(individual),"model counts,",len(averages),"panel comparisons and",
          len(costs),"budget comparisons.")
    for ds in datasets:
        groups=source(root,ds)
        sizes=(1,2,4,8,16,32) if ds=="box" else (32,) if ds=="fit" else ()
        ratios={}
        assigned=defaultdict(list)
        for m in MODELS:
            n,k,d,hits,plan=evaluate(groups[m].values(),sizes)
            rec=dict(n=n,k=k,failures=d)
            for key,x in hits.items():
                rec["hits_"+key]=x
                rec[key]=x/d
            for key in ("blank","tier"):
                delta=hits["print"]-hits[key]
                rec["net_"+key]=delta
                rec["gain_"+key]=delta/d
            same(individual.pop((ds,m)),rec)
            ratios[m]=(d,hits)
            for w in sizes:
                assigned[w].append(plan[w])
        for omit in ["none",*MODELS]:
            same(averages.pop((ds,omit)),means([ratios[m] for m in MODELS if m!=omit],PRIORITIES))
        for w in sizes:
            same(costs.pop((ds,str(w))),means(assigned[w],POLICIES))
        print("Matched",ds,"from raw margins with exact fractional hits.")
    assert not individual and not averages and not costs


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path,nargs="?",default=Path(__file__).resolve().parent/"results")
    if not __debug__:
        p.error("Enable Python assertions")
    verify(p.parse_args().results,["scam","rta","box","fit"])

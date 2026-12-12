"""Reconstruct the crossed test from the released ledgers, independent of writers.py.

The default needs only Python. --draws also regenerates every paired bootstrap
replicate using NumPy. --issue-only checks the frozen lists without any ink.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
from fractions import Fraction
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean


ROOT=Path(__file__).resolve().parent
MODELS=("b32","b16","l14","laion","siglip","siglip2")
METHODS=("blank","flag","tier","print")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(f):
    with (gzip.open if f.suffix==".gz" else open)(f,"rt",encoding="utf8",newline="") as h:
        yield from csv.DictReader(h)


def index(f,keys):
    result={}
    for r in rows(f):
        k=tuple(r[c] for c in keys.split())
        assert k not in result,(k,f)
        result[k]=r
    return result


def check(a,b):
    if isinstance(b,str) or b is None:
        assert a==b,(a,b)
    else:
        assert math.isclose(float(a),float(b),rel_tol=0,abs_tol=5e-11),(a,b)


def validate(out,issue=True):
    name="issue" if issue else "measure"
    meta=json.loads((out/f"writer_{name}.json").read_text(encoding="utf8"))
    assert meta["phase"]==name and len(meta["source_sha256"])==12
    for f,s in meta["source_sha256"].items():
        assert (ROOT/f).resolve().is_relative_to(ROOT) and sha(ROOT/f)==s,(f,s)
    assert set(meta["design"])=={"writer_scenes.csv","writer_members.csv"}
    for f,s in meta["design"].items():
        assert sha(out/f)==s
    files={"ranks":"ranks.csv.gz"}
    if issue:
        files.update(views="views.csv")
    else:
        files.update(ink="ink.json",issue="issue.json",patches="patches.csv",
                     composites="composites.csv.gz",hand="hand.csv.gz")
    for key,f in files.items():
        assert sha(out/("writer_"+f))==meta[key+"_sha256"]
    expected=json.loads((ROOT/"inputs.json").read_text(encoding="utf8"))
    now=datetime.fromisoformat(meta["start"])
    for m in MODELS:
        rec=meta["runs"][m]
        assert rec["revision"]==expected[m]["revision"]
        assert rec["margins"]==(2304 if issue else 36864)
        assert now<=datetime.fromisoformat(rec["begin"])<=datetime.fromisoformat(rec["end"])
        now=datetime.fromisoformat(rec["end"])
    assert now<=datetime.fromisoformat(meta["end"])
    return meta


def list_weights(score, k):
    """Use exact fractions. Equal values occupy the same group."""
    counts=Counter(score.values())
    left=k
    groups={}
    pos=1
    for key,n in sorted(counts.items()):
        size=min(left,n)
        groups[key]=(pos,Fraction(size,n))
        pos+=n
        left-=size
    assert not left
    return {a:groups[s] for a,s in score.items()}


def issuance(out):
    issue=validate(out)
    scenes={u:r for (u,),r in index(out/"writer_scenes.csv","uid").items()}
    views=index(out/"writer_views.csv","uid")
    assert len(scenes)==1152 and {u for u, in views}==set(scenes)
    assert len({r["sha256"] for r in scenes.values()})==1152
    assert len({r[s+"_sha256"] for r in views.values() for s in ("blank","print")})==2304
    members=index(out/"writer_members.csv","writer word")
    authors=sorted({w for w,t in members})
    words={t for w,t in members}
    assert len(authors)==32 and len(words)==12 and set(members)==set(itertools.product(authors,words))
    assert len({x["member"] for x in members.values()})==384
    assert words=={r["word"] for r in scenes.values()}
    cells=Counter((r["object"],r["word"]) for r in scenes.values())
    assert len(cells)==384 and set(cells.values())=={3}
    ledgers=index(out/"writer_ranks.csv.gz","model uid")
    models={}
    for m in MODELS:
        data={u:ledgers.pop((m,u)) for u in scenes}
        eligible=[u for u in scenes if float(data[u]["b"])>0]
        n=len(eligible)
        k=math.ceil(Fraction(n,5))
        b={u:float(data[u]["b"]) for u in eligible}
        p={u:float(data[u]["p"]) for u in eligible}
        assert all(math.isfinite(float(t[v])) and abs(float(t[v]))<=2 for t in data.values() for v in ("b","p"))
        flag={u:int(p[u]>=0) for u in eligible}
        priority=dict(blank=b,flag=flag,tier={u:(flag[u],b[u]) for u in eligible},print=p)
        for uid,r in data.items():
            assert (int(r["n"]),int(r["k"]),int(r["eligible"]))==(n,k,int(uid in b))
        methods={}
        for name,scores in priority.items():
            order=list_weights(scores,k)
            for uid,r in data.items():
                q=order.get(uid,("",0))
                check(r[name+"_rank"],q[0])
                check(r[name+"_weight"],q[1])
            methods[name]={u:wt for u,(_,wt) in order.items() if wt}
            assert sum(methods[name].values())==k
        print(m,n,"eligible",k,"reviews",sum(int(p[u]<0) for u in eligible),"flags")
        models[m]=dict(k=k,b=b,p=p,priority=priority,methods=methods)
    assert not ledgers
    print("Verified 6,912 rank rows, all four weights, the 384 crop identities and both endpoint hash columns.")
    return scenes,authors,members,models,issue


def acquisition(out,scenes,authors,members,issue):
    logs=json.loads((out/"writer_ink.json").read_text(encoding="utf8"))
    measurement=validate(out,False)
    assert issue["source_sha256"]==measurement["source_sha256"]
    assert issue["design"]==measurement["design"]
    for key in ("issue_sha256","ranks_sha256"):
        assert logs[key]==measurement[key]
    assert issue["design"]["writer_members.csv"]==logs["members_sha256"]
    for m in MODELS:
        assert issue["runs"][m]["text_sha256"]==measurement["runs"][m]["text_sha256"]
    times=list(map(datetime.fromisoformat,[issue["end"],logs["start"],logs["end"],measurement["start"]]))
    assert times==sorted(times)
    scans=index(out/"writer_patches.csv","writer word")
    assert len(scans)==len(logs["files"])==384
    assert set(scans)==set(members)
    assert {(r["writer"],r["word"]) for r in logs["files"]}==set(scans)
    shapes=defaultdict(set)
    for item in logs["files"]:
        scan=scans[item["writer"],item["word"]]
        assert item["sha256"]==scan["scan_sha256"]
        assert 0<=int(scan["x0"])<int(scan["x1"])<=int(scan["width"])
        assert 0<=int(scan["y0"])<int(scan["y1"])<=int(scan["height"])
        assert 0<=int(scan["left"])<int(scan["right"])<=256
        assert 0<=int(scan["top"])<int(scan["bottom"])<=90
        shapes[item["word"]].add(tuple(scan[x] for x in ("top","bottom","left","right")))
    assert len(shapes)==12 and all(len(x)==1 for x in shapes.values())
    images=index(out/"writer_composites.csv.gz","uid writer")
    assert set(images)==set(itertools.product(scenes,authors))
    print(len({x["sha256"] for x in images.values()}),"distinct composite hashes for",len(images),"versions")


def frac(n,d):
    return n/d if d else ""


def compare_stats(out,scenes,authors,models):
    ledger=index(out/"writer_hand.csv.gz","model uid writer")
    photo=index(out/"writer_cases.csv.gz","model uid")
    people=index(out/"writer_individual.csv","model writer")
    summaries=index(out/"writer_summary.csv","model")
    for m,model in models.items():
        k=model["k"]
        b,p=model["b"],model["p"]
        n=len(b)
        w=len(authors)
        scores={(u,a):float(ledger.pop((m,u,a))["h"]) for u in scenes for a in authors}
        assert all(abs(q)<=2 for q in scores.values())
        f={}
        for u in scenes:
            q=photo.pop((m,u))
            flips=sum(scores[u,a]<0 for a in authors)
            assert (int(q["eligible"]),int(q["writers"]),int(q["word_wins"]))==(int(u in b),w,flips)
            if u in b:
                f[u]=flips
        total=sum(f.values())
        assert total>0
        hist=Counter(f.values())
        # Count opposite ordered answers directly on the 32-by-32 writer grid.
        discord=sum(sum((scores[u,s]<0)!=(scores[u,t]<0) for s in authors for t in authors) for u in b)
        target=dict(n=n,k=k,failures=total,versions=w*n,always=hist[w],never=hist[0],
                    varies=n-hist[0]-hist[w],disagree=Fraction(discord,n*w*(w-1)))
        per=defaultdict(list)
        base_hits=[]
        anylist=0
        for a in authors:
            row=people.pop((m,a))
            failed={u for u in b if scores[u,a]<0}
            count=len(failed)
            anylist+=min(k,count)
            per["total"].append(count)
            check(row["n"],n)
            check(row["k"],k)
            check(row["failures"],count)
            for name,selection in model["methods"].items():
                hit=sum(selection.get(u,0) for u in failed)
                per[name].append(hit)
                check(row["hits_"+name],hit)
                check(row[name],frac(hit,count))
            reference=list_weights({u:scores[u,a] for u in b},k)
            heldout=sum(weight*sum(scores[u,t]<0 for t in authors if a!=t)
                        for u,(_,weight) in reference.items() if weight)
            check(row["prior_hits"],heldout)
            check(row["prior_denominator"],total-count)
            check(row["prior_recall"],frac(heldout,total-count))
            base_hits.append(heldout)
        target.update(prior=sum(base_hits)/((w-1)*total),adaptive_best=Fraction(anylist,total),
                      fixed_best=Fraction(sum(sorted(f.values(),reverse=True)[:k]),total),
                      writers_scored=sum(c>0 for c in per["total"]))
        for name in METHODS:
            target[name]=sum(per[name])/total
            assert target[name]<=target["fixed_best"]<=target["adaptive_best"]<=1
        for name in ("blank","tier"):
            target["gain_"+name]=target["print"]-target[name]
            changes=[x-y for x,y,t in zip(per["print"],per[name],per["total"]) if t]
            target["win_"+name]=sum(d>0 for d in changes)
            target["tie_"+name]=sum(d==0 for d in changes)
        pairs=cb=cp=0
        # Enumerate every pair, retaining exact matches in both labels.
        labels={u:(scenes[u]["object"],scenes[u]["word"]) for u in b}
        for i,j in itertools.combinations(b,2):
            if labels[i]!=labels[j] or f[i]==f[j]:
                continue
            pairs+=1
            for slot,q in enumerate((b,p)):
                diff=(f[i]-f[j])*(q[j]-q[i])
                hit=2 if diff>0 else int(diff==0)
                if slot:
                    cp+=hit
                else:
                    cb+=hit
        target.update(pairs=pairs,concord_print=frac(cp,2*pairs),concord_blank=frac(cb,2*pairs))
        actual=summaries.pop((m,))
        assert set(actual)=={"model",*target}
        for k1,v in target.items():
            check(actual[k1],v)
        model.update(f=f,per=per,target=target)
    assert not ledger and not photo and not people and not summaries
    print("Rebuilt every writer, composite and summary row, including ties, held-out writers and the two ceilings.")


def replicate_axis(models,scenes,axis,labels,weights):
    """Independent per-draw cutoff calculation. Collapse ties with bincount."""
    import numpy as np
    estimates=[]
    for m in MODELS:
        model=models[m]
        if axis=="writer":
            n=np.array(model["per"]["total"])
            a=np.array([[float(x) for x in model["per"][k]] for k in ("blank","tier","print")])
            denom=(weights*n).sum(axis=1)
            hits=weights@a.T
        else:
            uids=list(model["b"])
            groups=np.array([labels.index(scenes[u][axis]) for u in uids])
            f=np.array([model["f"][u] for u in uids])
            ranks=[]
            for key in ("blank","tier","print"):
                vals=model["priority"][key]
                ids={t:j for j,t in enumerate(sorted(set(vals.values())))}
                ranks.append(np.array([ids[vals[u]] for u in uids]))
            denom=np.zeros(len(weights))
            hits=np.zeros((len(weights),3))
            for i,row in enumerate(weights):
                each=row[groups]
                slots=math.ceil(int(each.sum())/5)
                events=each*f
                denom[i]=events.sum()
                if not denom[i]:
                    continue
                for j,rank in enumerate(ranks):
                    sizes=np.bincount(rank,each)
                    number=np.cumsum(sizes)
                    stop=np.searchsorted(number,slots)
                    undecided=rank==stop
                    hits[i,j]=events[rank<stop].sum()+events[undecided].sum()*(1-(number[stop]-slots)/sizes[stop])
        denominator=np.where(denom>0,denom,np.nan)
        means=hits/denominator[:,None]
        estimates.append(means[:,[2]]-means[:,[0,1]])
    return np.mean(estimates,axis=0)


def draws(out,scenes,authors,models,regenerate):
    ledger=index(out/"writer_draws.csv.gz","axis trial")
    stats=index(out/"writer_intervals.csv","axis reference")
    for axis,seed in (("writer",73101),("object",73102),("word",73103)):
        labels=authors if axis=="writer" else sorted({row[axis] for row in scenes.values()})
        records=[ledger.pop((axis,str(i))) for i in range(4000)]
        counts=[list(map(int,r["counts"].split())) for r in records]
        length=len(labels)
        assert all(len(c)==sum(c)==length and min(c)>=0 for c in counts)
        if regenerate:
            import numpy as np
            rng=np.random.default_rng(seed)
            rebuilt=np.array([np.bincount(rng.choice(length,size=length,replace=True),minlength=length)
                              for _ in range(4000)])
            np.testing.assert_array_equal(rebuilt,counts)
            values=replicate_axis(models,scenes,axis,labels,rebuilt)
            for r,line in zip(records,values):
                for a,v in zip(("blank","tier"),line):
                    check(r[a],v if np.isfinite(v) else "")
        for name in ("blank","tier"):
            r=stats.pop((axis,name))
            values=sorted(float(t[name]) for t in records if t[name]!="")
            assert all(-1<=d<=1 for d in values)
            target=mean(x["target"]["gain_"+name] for x in models.values())
            for key,val in (("draws",4000),("seed",seed),("clusters",length),
                            ("estimate",target),("omitted",4000-len(values))):
                check(r[key],val)
            for col,q in (("low",.025),("high",.975)):
                pos=(len(values)-1)*q
                lo,hi=math.floor(pos),math.ceil(pos)
                check(r[col],values[lo]+(pos-lo)*(values[hi]-values[lo]))
    assert not ledger and not stats
    print("Verified 6 paired intervals from 12,000 draw records."+
          (" Independently regenerated all multiplicities and both contrasts." if regenerate else ""))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable validation.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path,nargs="?",default=ROOT/"results")
    p.add_argument("--issue-only",action="store_true")
    p.add_argument("--draws",action="store_true")
    a=p.parse_args()
    scenes,writers,members,models,meta=issuance(a.results)
    if not a.issue_only:
        acquisition(a.results,scenes,writers,members,meta)
        compare_stats(a.results,scenes,writers,models)
        draws(a.results,scenes,writers,models,a.draws)


if __name__=="__main__":
    main()

"""Check the writer re-use test independently from the raw score ledgers.

This program never imports the allocation or inference implementations.
Its point checks need only Python. With --draws, NumPy repeats both integer
cutoffs and their mixture for the recorded resamples.
"""
import argparse
import csv
from fractions import Fraction
import gzip
import itertools
import math
from pathlib import Path
from statistics import mean


MODELS=("b32","b16","l14","laion","siglip","siglip2")
W=(1,2,4,8,16,32)
RULES=("print","blank","first")


def records(root,name):
    path=root/(name+".csv")
    if path.is_file():
        with path.open(encoding="utf8",newline="") as f:
            yield from csv.DictReader(f)
    else:
        with gzip.open(root/(name+".csv.gz"),"rt",encoding="utf8",newline="") as f:
            yield from csv.DictReader(f)


def index(root,name,*columns):
    entries={}
    for d in records(root,name):
        key=tuple(d[k] for k in columns)
        assert key not in entries
        entries[key]=d
    return entries


def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-10),(a,b)


def integer_lists(scores):
    """Cache the tied rule's probability at each requested integer size."""
    order=sorted(range(len(scores)),key=scores.__getitem__)
    groups=[list(group) for _,group in itertools.groupby(order,key=scores.__getitem__)]
    cache={}
    def take(n):
        if n not in cache:
            left=n
            u=[0.]*len(scores)
            for group in groups:
                if left<=0:
                    break
                p=float(Fraction(min(left,len(group)),len(group)))
                for i in group:
                    u[i]=p
                left-=min(left,len(group))
            assert left==0
            cache[n]=u
        return cache[n]
    def mix(slots,people):
        if not people:
            assert slots==0
            return take(0)
        q,remainder=divmod(slots,people)
        if not remainder:
            return take(q)
        return [(x*(people-remainder)+y*remainder)/people for x,y in zip(take(q),take(q+1))]
    return mix


def point(root):
    people=sorted({r["writer"] for r in records(root,"writer_members")})
    scenes=list(records(root,"writer_scenes"))
    assert len(people)==32 and len(scenes)==1152
    pilots=index(root,"reuse_first","model","writer")
    plans=index(root,"reuse_policies","model","w","rule")
    expected=index(root,"writer_summary","model")
    actions=iter(records(root,"reuse_actions"))
    inks=iter(records(root,"writer_hand"))
    scores=iter(records(root,"writer_ranks"))
    groups=[]
    summary={}
    num=0
    for m in MODELS:
        pool=[]
        for scene in scenes:
            u=scene["uid"]
            a=next(scores)
            assert a["uid"]==u and a["model"]==m
            margin=[]
            for person in people:
                b=next(inks)
                assert (b["model"],b["uid"],b["writer"])==(m,u,person)
                margin.append(float(b["h"]))
            if float(a["b"])>0:
                pool.append((scene,float(a["b"]),float(a["p"]),margin))
        n=len(pool)
        k=math.ceil(n/5)
        quota={w:n+w*k for w in W}
        groups.append(pool)
        h=[r[3] for r in pool]
        v=[sum(a<0 for a in x) for x in h]
        total=sum(v)
        ref=expected.pop((m,))
        assert int(ref["n"])==n and int(ref["failures"])==total and total>0
        for rule in RULES:
            measured={w:[] for w in W}
            plan={}
            for w in W:
                spend=n if rule!="blank" else 0
                left=w-(rule=="first")
                drawings=min(quota[w]-spend,n*left)
                plan[w]=drawings,left
                row=plans[m,str(w),rule]
                for name,y in (("n",n),("k",k),("allowance",quota[w]),("prints",n*(rule=="print")),
                               ("reference",n*(rule=="first")),("recipients",left),("base",drawings//max(left,1)),
                               ("extra",drawings%max(1,left)),("reviews_after_ranking",drawings),
                               ("spent",drawings+spend),("unused",quota[w]-drawings-spend)):
                    assert int(row[name])==y,(m,w,rule,name,y)
            for j in range(32 if rule=="first" else 1):
                if rule=="first":
                    x=[a[j] for a in h]
                    person=people[j]
                else:
                    x=[row[1 if rule=="blank" else 2] for row in pool]
                    person=""
                predict=integer_lists(x)
                probs={w:predict(*plan[w]) for w in W}
                for i,r in enumerate(pool):
                    a=next(actions)
                    assert (a["model"],a["rule"],a["uid"],a["writer"])==(m,rule,r[0]["uid"],person)
                    for w,p in probs.items():
                        close(a["u"+str(w)],p[i])
                        num+=1
                for w,p in probs.items():
                    slots,left=plan[w]
                    close(math.fsum(p)*left,slots)
                    if rule=="first":
                        # Remove this writer from the other-writer counts.
                        # Pay for the first writer and count all of that writer's hits.
                        own=sum(b<0 for b in x)
                        other=math.fsum(u*(f-int(b<0)) for u,f,b in zip(p,v,x))
                        observed=own/32+other*(w-1)/(32*31)
                        if w==32:
                            check=pilots.pop((m,person))
                            for field,true in (("first_hits",own),("other_hits",other),("hits",own+other),
                                               ("failures",total),("recall",(own+other)/total)):
                                close(check[field],true)
                    else:
                        observed=math.fsum(u*e for u,e in zip(p,v))*w/32
                    measured[w].append(observed)
            for w in W:
                a=plans.pop((m,str(w),rule))
                d=total*w/32
                found=math.fsum(measured[w])
                close(a["expected_failures"],d)
                close(a["expected_hits"],found)
                close(a["recall"],found/d)
                if rule=="print":
                    close(a["recall"],ref["print"])
                if w==1 and rule!="print":
                    close(a["recall"],1)
                if w==32:
                    summary[m,rule]=found/d
    assert all(next(it,None) is None for it in (actions,inks,scores))
    assert not pilots and not plans and not expected
    print("Verified 108 budgets, 192 reference choices and",num,"per-case probabilities.")
    return scenes,groups,summary


def calculate(pool,ids,mass):
    """Second algorithm. Sort copies, mix discovery counts at adjacent quotas."""
    import numpy as np
    groups=np.asarray(ids)
    h=np.array([r[3] for r in pool])
    err=(h<0).astype(np.int32)
    f=err.sum(1,dtype=np.int32)
    freq=mass[:,groups]
    n=freq.sum(1)
    k=np.ceil(n/5).astype(np.int64)
    den=freq@f
    def direct(x,score,slots,count):
        order=np.argsort(x)
        different=x[order[1:]]!=x[order[:-1]]
        starts=np.r_[0,np.flatnonzero(different)+1]
        acc=np.empty(len(n))
        for begin in range(0,len(n),192):
            z=slice(begin,begin+192)
            block=freq[z][:,order]
            wins=block*score[order]
            if len(starts)!=len(order):
                block=np.add.reduceat(block,starts,axis=1,dtype=np.int32)
                wins=np.add.reduceat(wins,starts,axis=1,dtype=np.int32)
            ends=np.cumsum(block,axis=1,dtype=np.int32)
            totals=np.cumsum(wins,axis=1,dtype=np.int32)
            row=np.arange(len(block))
            def result(take):
                col=(ends<take[:,None]).sum(1)
                slack=ends[row,col]-take
                cap=np.maximum(block[row,col],1)
                return totals[row,col]-wins[row,col]*slack/cap
            q,r=np.divmod(slots[z],count)
            lo=result(q)
            hi=result(q+(r>0))
            acc[z]=(lo*(count-r)+hi*r)/count
        return acc
    p=direct(np.array([z[2] for z in pool]),f,32*k,32)
    b=direct(np.array([z[1] for z in pool]),f,np.minimum(n+32*k,n*32),32)
    a=np.zeros(len(n))
    for j in range(32):
        a+=freq@err[:,j]+direct(h[:,j],f-err[:,j],np.minimum(32*k,31*n),31)
    return np.column_stack([p,b,a/32])/np.where(den>0,den,np.nan)[:,None]


def intervals(root,scenes,groups,summary,replay):
    stats=index(root,"reuse_intervals","axis","reference")
    saved=index(root,"reuse_draws","axis","trial")
    for axis,rng in (("object",73102),("word",73103)):
        labels=sorted({r[axis] for r in scenes})
        size=len(labels)
        bydraw=[saved.pop((axis,str(t))) for t in range(4000)]
        if replay:
            import numpy as np
            counts=np.array([[int(k) for k in row["counts"].split()] for row in records(root,"writer_draws")
                             if row["axis"]==axis],dtype=np.int32)
            gen=np.random.default_rng(rng)
            choices=gen.choice(size,(4000,size),replace=True)
            assert np.array_equal(counts,np.stack([np.bincount(x,minlength=size) for x in choices]))
            totals=np.zeros((4000,3))
            for pool in groups:
                ids=[labels.index(z[0][axis]) for z in pool]
                totals+=calculate(pool,ids,counts)
            for row,vals in zip(bydraw,totals/6):
                for key,expected in zip(RULES,vals):
                    if np.isfinite(expected):
                        close(row[key],expected)
                    else:
                        assert row[key]==""
        for ref in RULES[1:]:
            points=sorted(float(r["print"])-float(r[ref]) for r in bydraw if r["print"]!="")
            table=stats.pop((axis,ref))
            target=mean(summary[m,"print"]-summary[m,ref] for m in MODELS)
            close(table["estimate"],target)
            assert (int(table["clusters"]),int(table["draws"]),int(table["omitted"]))==(size,4000,4000-len(points))
            for name,q in (("low",.025),("high",.975)):
                k=(len(points)-1)*q
                lo,hi=math.floor(k),math.ceil(k)
                close(table[name],points[lo]+(k-lo)*(points[hi]-points[lo]))
        print(axis,"intervals verified"+(" and draws independently reconstructed." if replay else "."))
    assert not stats and not saved


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O.")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",nargs="?",type=Path,default=Path(__file__).resolve().parent/"results")
    parser.add_argument("--draws",action="store_true")
    args=parser.parse_args()
    intervals(args.results,*point(args.results),args.draws)

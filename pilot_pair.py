"""When do two post-pilot questions suffice? Five fixed policies on the same draws."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from analyze import eligible_pool, load_ledgers, write_table
from grid_analysis import ALL, LEVELS, MODELS, read_grid
from opacity import select
from project import write_rows
from split_search import pilot_rank, sample_bin, select_split


RULES = ("adj7","toward7","toward10","stop2","sample")


def limited(n, k, query, ids, mode):
    """Only a binary callback, sample indices, population size and quota are available."""
    ids=np.asarray(ids,dtype=int)
    if (not 0<k<=n or ids.ndim!=1 or not len(ids) or len(set(ids))!=len(ids)
            or ids.min()<0 or ids.max()>=n or mode not in RULES[:-1]):
        raise ValueError("Invalid pilot, quota or policy")
    rank=(len(ids)*k+n-1)//n if mode in ("adj7","toward7") else pilot_rank(n,k,len(ids))[0]
    cache=np.full((n,33),-1,np.int8)
    calls=rounds=0

    def ask(rows,j):
        nonlocal calls, rounds
        if j==0 or j==33:
            return np.full(len(rows),j==33,dtype=bool)
        assert len(rows) and 1<=j<=32
        new=rows[cache[rows,j]<0]
        if len(new):
            answers=np.asarray(query(new,j))
            if answers.shape!=new.shape or not np.isin(answers,[0,1]).all():
                raise ValueError("Nonbinary response")
            cache[new,j]=answers
            calls+=len(new)
            rounds+=1
        return cache[rows,j].astype(bool)

    raw=sample_bin(ids,rank,ask)
    first=raw if mode in ("adj7","toward7") else min(raw,32)
    stats=dict(pilot_calls=calls,rank=rank,pilot_bin=raw,first=first)
    w=np.zeros(n)
    group=np.arange(n)
    win=ask(group,first)
    npos=int(win.sum())
    stats["positives"]=npos
    under=npos<k
    if npos>k:
        active,left=group[win],k
    else:
        w[win]=1
        active,left=group[~win],k-npos
    j=0
    if 0<left<len(active):
        if mode=="adj7":
            j=first-1
        elif mode=="stop2":
            lo,hi=(first,33) if under else (0,first)
            if hi-lo>1:
                j=(hi+lo)//2
        else:
            j=first+1 if under else first-1
        if 0<j<33:
            y=ask(active,j)
            count=int(y.sum())
            if count>left:
                active=active[y]
            else:
                w[active[y]]=1
                active=active[~y]
                left-=count
    if left:
        w[active]=left/len(active)
    assert np.isclose(w.sum(),k) and np.all((w>=0)&(w<=1))
    assert np.count_nonzero(cache>=0)==calls
    stats.update(second=j if 0<j<33 else 0,calls=calls,rounds=rounds,per_case=calls/n)
    return w,stats


def run(root):
    primary=load_ledgers(root)
    logs=pd.read_csv(root/"split_draws.csv",keep_default_na=False)
    logs=logs[logs.variant.eq("calibrated")&logs.a.eq(32)]
    conv=pd.read_csv(root/"confirmation_draws.csv",keep_default_na=False)
    detail=[]
    for m in (*ALL,"conv"):
        pairs=read_grid(root,m,primary)
        for ds,data in pairs.items():
            frame=eligible_pool(data,LEVELS)
            bits=frame[LEVELS].to_numpy()<0
            n=len(frame)
            k=(n+4)//5
            # A separate cache is maintained inside each selector, including Sample.
            def query(indices,j):
                return bits[indices,j-1]
            base,_,_=select(n,k,query)
            panel="conv" if m=="conv" else ("main" if m in MODELS else "extra")
            chosen=conv[conv.dataset.eq(ds)] if m=="conv" else logs[logs.dataset.eq(ds)&logs.model.eq(m)]
            assert list(chosen.trial)==list(range(256))
            for rec in chosen.itertuples():
                ids=np.fromstring(rec.members,dtype=int,sep=" ")
                assert len(ids)==32 and (32*k+n-1)//n==7
                rank=pilot_rank(n,k,32)[0]
                assert rank==10
                u,info=select_split(n,k,query,ids=ids,rank=rank)
                assert info["first"]==(rec.sample_level if m=="conv" else rec.first)
                assert info["calls"]==(rec.sample_calls if m=="conv" else rec.calls)
                assert info["rounds"]==(rec.sample_rounds if m=="conv" else rec.rounds)
                variants={rule:limited(n,k,query,ids,rule) for rule in RULES[:-1]}
                for key in ("toward10","stop2"):
                    assert all(variants[key][1][a]==info[a] for a in ("first","pilot_calls","positives"))
                assert variants["stop2"][1]["calls"]<=info["calls"]
                assert variants["stop2"][1]["rounds"]<=info["rounds"]
                info.update(rank=rank,pilot_bin=variants["stop2"][1]["pilot_bin"],
                            second=variants["stop2"][1]["second"])
                variants["sample"]=u,info
                # Evaluation only. No policy sees y.
                y=frame.h.to_numpy()<0
                assert np.isclose((u@y)/y.sum(),rec.sample_recall if m=="conv" else rec.recall,rtol=0,atol=1e-10)
                for method,(w,r) in variants.items():
                    detail.append(dict(panel=panel,dataset=ds,model=m,trial=rec.trial,method=method,
                           n=n,k=k,failures=int(y.sum()),**{j:r[j] for j in
                           ("rank","pilot_bin","first","second","pilot_calls","positives","calls","rounds")},
                           per_case=r["per_case"],recall=float((w@y)/y.sum()),
                           sample_gain_pp=float(100*((u-w)@y)/y.sum()),mass=abs(base-w).sum()/2,
                           changed=np.count_nonzero(w!=base)))
    assert len(detail)==25600
    write_rows(detail,root/"pilot_pair_draws.csv.gz")
    frame=pd.DataFrame(detail)
    fields=["pilot_calls","calls","rounds","per_case","recall","sample_gain_pp","mass","changed"]
    pools=frame.groupby(["panel","dataset","model","method"],sort=False)[fields].mean().reset_index()
    assert len(pools)==100
    write_table(pools.to_dict("records"),root/"pilot_pair.csv")
    print(pools.groupby(["panel","dataset","method"],sort=False)[fields[2:-1]].mean().to_string())


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=Path("results"))
    run(ap.parse_args().results)

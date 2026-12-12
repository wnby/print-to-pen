"""Evaluate the exact filter on the previously released 32-bit grids."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from analyze import load_ledgers, write_table
from certificate import certificate
from exact import DYADIC, filter_exact, strict_rank
from grid_analysis import ALL, PANELS, path_info, read_grid
from metrics import budget
from opacity import bins, from_scores, select
from split_search import reference_bins

SIZES=(32,16,64,128)


def evaluate(ds,model,bits,prior,tables):
    n=len(bits)
    k=budget(n,20)
    z=bins(bits)
    v=int((bits[:,:-1]&~bits[:,1:]).any(axis=1).sum())
    certificate_calls, boundary=certificate(bits,k)
    base, q, steps=select(n,k,lambda i,j:bits[i,j-1])
    np.testing.assert_array_equal(base,from_scores(z,k))
    assert n<=certificate_calls<=q
    touched=np.zeros_like(bits)
    counts=np.zeros(n,dtype=int)
    def full(ix,j):
        counts[ix]+=1
        return bits[ix,j-1]
    select(n,k,full)
    assert int(counts.sum())==q
    def ask(ix,j):
        assert len(ix)>0 and not touched[ix,j-1].any()
        touched[ix,j-1]=True
        return bits[ix,j-1]

    meta=dict(panel="main" if model in PANELS["main"] else "extra",dataset=ds,model=model)
    fixed={}
    for j in DYADIC:
        touched.fill(False)
        w,log=filter_exact(n,k,ask,first=j)
        cost=log["calls"]
        assert int(touched.sum())==cost
        assert np.array_equal(base,w)
        prefix=int((z<=j).sum())
        lower=int((counts[~bits[:,j-1]]-1).sum())
        extra=int((bits[:,j-1]&(z>j)).sum())
        assert extra<=v
        assert log["fallback"]==int(j<32 and prefix<=k)
        if not log["fallback"]:
            assert cost==q-lower+extra
        assert certificate_calls<=cost<=q+(n if log["fallback"] else v)
        fixed[j]=(cost,touched.copy())
        tables["fixed"].append(dict(**meta,**log,n=n,k=k,reversals=v,prefix=prefix,
                                    full_calls=q,certificate=certificate_calls,boundary=boundary,
                                    skipped=lower if not log["fallback"] else 0,
                                    overhead=cost-q if log["fallback"] else extra))

    raw_weights={j:from_scores(reference_bins(bits,j),k) for j in range(1,33)}
    for a in SIZES:
        rank,tail=strict_rank(n,k,a)
        sources=prior[prior.a.eq(a)].sort_values("trial")
        assert sources.trial.to_list()==list(range(256))
        draws=[]
        for trial in sources.itertuples():
            ids=np.fromstring(trial.members,dtype=int,sep=" ")
            assert len(ids)==a
            touched.fill(False)
            w,log=filter_exact(n,k,ask,ids=ids)
            j=log["first"]
            p=log["pilot_calls"]
            cost,baseline_queries=fixed[j]
            assert p<=6*a and log["rank"]==rank
            assert int(touched.sum())==log["calls"]
            assert (touched[baseline_queries]).all()
            assert cost<=log["calls"]<=cost+p
            assert certificate_calls<=log["calls"]<=q+p+n
            assert log["fallback"] or log["calls"]<=q+p+v
            limit=int(log["calls"]>q+p+v)
            error=float(np.max(np.abs(w-base)))
            assert error==0
            raw=raw_weights[trial.first]
            draws.append(dict(**meta,a=a,trial=trial.trial,**log,extra=log["calls"]-q,
                              saved=(q-log["calls"])/q,over=int(log["calls"]>q),
                              exceeds_small_bound=limit,max_error=error,
                              sample_changed=int((raw!=base).sum()),sample_calls=trial.calls,
                              shifted_mass=float(np.abs(raw-base).sum()/2)))
        tables["draws"].extend(draws)
        df=pd.DataFrame(draws)
        fields=("calls","rounds","per_case","saved","at_full","fallback","over",
                "exceeds_small_bound","pilot_calls","sample_changed","sample_calls","shifted_mass")
        tables["summary"].append(dict(**meta,n=n,k=k,reversals=v,full_calls=q,
                                      full_rounds=len(steps),certificate=certificate_calls,
                                      a=a,repeats=len(df),rank=rank,tail=tail,
                                      max_error=df.max_error.max(),
                                      **df[list(fields)].mean().to_dict()))


def run(root):
    primary=load_ledgers(root)
    prior=pd.read_csv(root/"split_draws.csv").query("variant == 'calibrated'")
    tables={k:[] for k in ("draws","fixed","summary")}
    for model in ALL:
        print("Exact filter",model,flush=True)
        data=read_grid(root,model,primary)
        for ds,rows in data.items():
            sample=prior[prior.dataset.eq(ds)&prior.model.eq(model)]
            assert len(sample)==4*256
            # Pass no outcomes, labels or continuous scores.
            evaluate(ds,model,path_info(rows)["bits"],sample,tables)
    for name,rows in tables.items():
        write_table(rows,root/("exact_"+name+".csv"))
    s=pd.DataFrame(tables["summary"])
    s["floor"]=s.certificate/s.n
    s["full"]=s.full_calls/s.n
    s["sample"]=s.sample_calls/s.n
    cols=["floor","full","sample","per_case","saved","fallback","over","at_full","rounds",
          "exceeds_small_bound","sample_changed","max_error"]
    print(s.groupby(["panel","dataset","a"])[cols].mean().round(5).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    run(p.parse_args().results)

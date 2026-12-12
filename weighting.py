"""Compare equal weight per model with equal weight per observed failure.

This descriptive check never changes a model's own quota, list or outcomes.
See workflow/weighting.md for its exploratory status.
"""
import argparse
import csv
from math import fsum
from pathlib import Path

MODELS=("b32","b16","l14","laion","siglip","siglip2")
METHODS=("blank","flag","tier","print")
PLANS=("blank","first","print")


def take(folder,name):
    with (folder/(name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def counts(root,dataset):
    """Collect each numerator from the originally evaluated policies."""
    if dataset in ("scam","rta"):
        lookup={"flag_blank":"tier","print":"print","blank":"blank","flag":"flag"}
        source=[r for r in take(root,"ranking")
                if r["sample"]=="own" and r["prompt"]=="ensemble" and
                r["method"] in lookup and r["dataset"]==dataset]
    elif dataset=="box":
        source=take(root,"writer_individual")
    else:
        assert dataset=="fit"
        source=[r for r in take(root,"fit_summary") if r["group"]=="all"]
    out=[]
    for model in MODELS:
        part=[r for r in source if r["model"]==model]
        (n,k),={(int(r["n"]),int(r["k"])) for r in part}
        assert k==(n+4)//5 and all(int(r["n"])==n and int(r["k"])==k for r in part)
        if dataset=="box":
            assert len(part)==len({r["writer"] for r in part})==32
            total=sum(int(r["failures"]) for r in part)
            hits={key:fsum(float(r["hits_"+key]) for r in part) for key in METHODS}
        elif dataset=="fit":
            entry,=part
            total=int(entry["fit_failures"])
            hits={key:float(entry["fit_hits_"+key]) for key in METHODS}
        else:
            total=int(part[0]["failures"])
            assert len(part)==4 and all(int(r["failures"])==total for r in part)
            hits={lookup[r["method"]]:float(r["hits"]) for r in part}
        assert total>0 and set(hits)==set(METHODS)
        one=dict(dataset=dataset,model=model,n=n,k=k,failures=total)
        for key in METHODS:
            assert 0<=hits[key]<=total+1e-7
            one["hits_"+key]=hits[key]
            one[key]=hits[key]/total
        for ref in ("blank","tier"):
            one["net_"+ref]=hits["print"]-hits[ref]
            one["gain_"+ref]=one["net_"+ref]/total
        out.append(one)
    return out


def aggregate(records,fields,denom):
    """Ratios for a uniform model, then for a uniform failure."""
    total=fsum(float(rec[denom]) for rec in records)
    assert total>0
    result=dict(models=len(records),failures=total)
    for key in fields:
        numerators=[float(rec["hits_"+key]) for rec in records]
        result["hits_"+key]=fsum(numerators)
        result["model_"+key]=fsum(x/float(r[denom]) for x,r in zip(numerators,records))/len(numerators)
        result["pool_"+key]=result["hits_"+key]/total
    for ref in ("blank","tier" if "tier" in fields else "first"):
        result["net_"+ref]=result["hits_print"]-result["hits_"+ref]
        for what in ("model","pool"):
            result[what+"_gain_"+ref]=result[what+"_print"]-result[what+"_"+ref]
    return result


def budgets(root,dataset):
    if dataset=="box":
        all_rows=take(root,"reuse_policies")
        sizes=(1,2,4,8,16,32)
    else:
        assert dataset=="fit"
        all_rows=[r for r in take(root,"fit_cost") if r["render"]=="fit"]
        sizes=(32,)
    lookup={(r["model"],int(r["w"]),r["rule"]):r for r in all_rows}
    assert len(lookup)==len(all_rows)==18*len(sizes)
    output=[]
    for w in sizes:
        group=[]
        for m in MODELS:
            actions=[lookup[(m,w,k)] for k in PLANS]
            den,={float(r["expected_failures"]) for r in actions}
            budget,={int(r["allowance"]) for r in actions}
            assert 0<den and budget==int(actions[0]["n"])+w*int(actions[0]["k"])
            group.append(dict(expected=den,**{"hits_"+r["rule"]:r["expected_hits"] for r in actions}))
        output.append(dict(dataset=dataset,w=w,**aggregate(group,PLANS,"expected")))
    return output


def summaries(root,datasets):
    items,points,price=[],[],[]
    for ds in datasets:
        rows=counts(root,ds)
        items.extend(rows)
        for drop in ("none",*MODELS):
            group=[r for r in rows if r["model"]!=drop]
            points.append(dict(dataset=ds,omitted=drop,**aggregate(group,METHODS,"failures")))
        if ds in ("box","fit"):
            price.extend(budgets(root,ds))
    return dict(counts=items,recall=points,budget=price)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    args=p.parse_args()
    results=summaries(args.results,("scam","rta","box","fit"))
    for name,rows in results.items():
        with (args.results/("weight_"+name+".csv")).open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for entry in results["recall"]:
        if entry["omitted"]!="none":
            continue
        print(entry["dataset"],"print minus flag then blank, points",
              *[round(100*entry[k+"_gain_tier"],3) for k in ("model","pool")],
              "net hits",entry["net_tier"])


if __name__=="__main__":
    main()

"""Check both geometries, paired outcomes, quotas and intervals with different code.

The default path uses only Python. --draws also computes every resample using
the independent count-by-rank implementation from verify_writers.
"""
import argparse
from collections import Counter
from datetime import datetime
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
from statistics import mean

from verify_writers import (ROOT, MODELS, METHODS, check, index, issuance, list_weights,
                            replicate_axis, rows, sha, validate)


def inputs(out,scenes,writers):
    box=validate(out,False)
    fit=json.loads((out/"fit_measure.json").read_bytes())
    assert fit["primary_sha256"]==sha(out/"writer_measure.json")
    for k in ("environment","ink_sha256","ranks_sha256","design"):
        assert fit[k]==box[k]
    assert fit["source_sha256"]=={**box["source_sha256"],**{
        n:sha(ROOT/n) for n in ("fit_pixels.py","fit_infer.py","workflow/fit.md")}}
    for key,f in (("hand","fit_hand.csv.gz"),("patches","fit_patches.csv"),
                  ("composites","fit_composites.csv.gz")):
        assert sha(out/f)==fit[key+"_sha256"]
    clock=[box["end"],fit["start"]]
    assert list(fit["runs"])==list(MODELS)
    for m in MODELS:
        entry=fit["runs"][m]
        for k in ("text_sha256","revision","margins"):
            assert box["runs"][m][k]==entry[k]
        clock.extend([entry["begin"],entry["end"]])
    clock.append(fit["end"])
    stamps=[datetime.fromisoformat(t) for t in clock]
    assert stamps==sorted(stamps)
    old=index(out/"writer_patches.csv","writer word")
    same=set()
    for row in rows(out/"fit_patches.csv"):
        word,author=row["word"],row["writer"]
        base=old.pop((author,word))
        assert row["scan_sha256"]==base["scan_sha256"]
        assert row["box_sha256"]==base["patch_sha256"]
        sw,sh,w,h=[int(base[b])-int(base[a]) for a,b in
                   (("x0","x1"),("y0","y1"),("left","right"),("top","bottom"))]
        assert (sw,sh,w,h)==tuple(int(row[k]) for k in ("scan_w","scan_h","box_w","box_h"))
        ratio=min(Fraction(w,sw),Fraction(h,sh))
        x,y=[max(1,math.floor(Fraction(1,2)+ratio*n)) for n in (sw,sh)]
        assert x==int(row["width"]) and y==int(row["height"])
        assert (w-x)//2+int(base["left"])==int(row["x"])
        assert (h-y)//2+int(base["top"])==int(row["y"])
        check(row["stretch"],Fraction(w*sh,h*sw))
        check(row["area_fraction"],Fraction(x*y,w*h))
        identical=row["patch_sha256"]==base["patch_sha256"]
        assert int(row["identical"])==identical and (identical or (x,y)!=(w,h))
        if identical:
            same.add((author,word))
    assert not old
    render=index(out/"writer_composites.csv.gz","uid writer")
    control=set()
    new=index(out/"fit_composites.csv.gz","uid writer")
    for uid,author in itertools.product(scenes,writers):
        equal=render.pop((uid,author))==new.pop((uid,author))
        assert equal==((author,scenes[uid]["word"]) in same)
        if equal:
            control.add((uid,author))
    assert not render and not new
    return control


def expected(score,events,slots):
    """Sum expected hits over ties, allowing an exact rational quota per person."""
    groups=list_weights(score,slots)
    return sum(weight*events[u] for u,(_,weight) in groups.items() if weight)


def cost_checks(c,people,model,key,tag,obs,events):
    n,k,h=len(events),model["k"],len(people)
    bill=n+k*h
    total=sum(events.values())
    for rule in ("print","blank","first"):
        entry=c.pop((key,tag,rule))
        count=h-(rule=="first")
        slots=min(bill-(0 if rule=="blank" else n),count*n)
        q,extra=divmod(slots,count)
        for f,val in dict(n=n,k=k,w=h,allowance=bill,prints=n if rule=="print" else 0,
                          reference=n if rule=="first" else 0,recipients=count,base=q,
                          extra=extra,reviews_after_ranking=slots,spent=bill,unused=0).items():
            assert int(entry[f])==val
        if rule=="first":
            hits=[]
            for j in range(h):
                margins={u:obs[u][j] for u in events}
                remainder={u:events[u]-int(margins[u]<0) for u in events}
                reference_hits=total-sum(remainder.values())
                hits.append(reference_hits+expected(margins,remainder,Fraction(slots,count)))
            found=mean(hits)
        else:
            found=expected(model["priority"][rule],events,Fraction(slots,count))
        check(entry["expected_hits"],found)
        check(entry["expected_failures"],total)
        check(entry["recall"],found/total)


def check_groups(key,data,sets,scenes,model,tab):
    full={}
    for name,words in sets.items():
        ids=[u for u in model["b"] if scenes[u]["word"] in words]
        n,k=len(ids),math.ceil(len(ids)/5)
        row=tab.pop((key,name))
        events=Counter((a<0,b<0) for u in ids for a,b in zip(data["box"][u],data["fit"][u]))
        for field,val in dict(n=n,k=k,versions=32*n,box_only=events[True,False],
                              both=events[True,True],fit_only=events[False,True],
                              neither=events[False,False]).items():
            assert int(row[field])==val
        check(row["switch_rate"],Fraction(events[True,False]+events[False,True],32*n))
        gains={}
        for tag,obs in data.items():
            by_case={u:sum(v<0 for v in obs[u]) for u in ids}
            total=sum(by_case.values())
            assert int(row[tag+"_failures"])==total
            recall={}
            for rule in METHODS:
                ranking={u:model["priority"][rule][u] for u in ids}
                hits=expected(ranking,by_case,k)
                check(row[tag+"_hits_"+rule],hits)
                recall[rule]=hits/total if total else ""
                check(row[tag+"_"+rule],recall[rule])
            for rule in ("blank","tier"):
                gains[tag,rule]=recall["print"]-recall[rule] if total else ""
                check(row[tag+"_gain_"+rule],gains[tag,rule])
            if name=="all":
                assert total
                per={"total":[sum(obs[u][j]<0 for u in ids) for j in range(32)]}
                for method in ("blank","tier","print"):
                    per[method]=[sum(w for u,w in model["methods"][method].items() if obs[u][j]<0)
                                 for j in range(32)]
                full[tag]={**model,"f":by_case,"per":per}
        for rule in ("blank","tier"):
            a,b=gains["box",rule],gains["fit",rule]
            check(row["change_"+rule],b-a if a!="" and b!="" else "")
    return full


def percentiles(v):
    ordered=sorted(v)
    for prob in (Fraction(1,40),Fraction(39,40)):
        pos=prob*(len(v)-1)
        j=math.floor(pos)
        yield ordered[j]+float(pos-j)*(ordered[math.ceil(pos)]-ordered[j])


def resampling(out,scenes,people,panels,rebuild):
    fit=index(out/"fit_draws.csv.gz","axis trial")
    box=index(out/"writer_draws.csv.gz","axis trial")
    contrasts=index(out/"fit_intervals.csv","axis contrast")
    results=index(out/"fit_summary.csv","model group")
    names=[prefix+"_"+k for prefix in ("box_gain","fit_gain","change") for k in ("blank","tier")]
    for axis,seed in (("writer",73101),("object",73102),("word",73103)):
        levels=people if axis=="writer" else sorted({s[axis] for s in scenes.values()})
        if rebuild:
            import numpy as np
            rng=np.random.default_rng(seed)
            ids=rng.integers(0,len(levels),size=(4000,len(levels)))
            counts=np.vstack([np.bincount(x,minlength=len(levels)) for x in ids])
            independent=[replicate_axis(panels[t],scenes,axis,levels,counts) for t in ("box","fit")]
        common=[]
        for i in range(4000):
            rec=fit.pop((axis,str(i)))
            ref=box.pop((axis,str(i)))
            assert rec["counts"]==ref["counts"]
            if rebuild:
                assert list(map(int,rec["counts"].split()))==counts[i].tolist()
                first,later=[v[i] for v in independent]
                ok=all(map(math.isfinite,[*first,*later]))
                assert ok==bool(rec[names[0]])
                if ok:
                    for label,val in zip(names,[*first,*later,*(later-first)]):
                        check(rec[label],val)
            if not rec[names[0]]:
                assert all(not rec[k] for k in names)
                continue
            for rule in ("blank","tier"):
                check(rec["box_gain_"+rule],float(ref[rule]))
                check(rec["change_"+rule],float(rec["fit_gain_"+rule])-float(ref[rule]))
            common.append(rec)
        for name in names:
            stat=contrasts.pop((axis,name))
            assert int(stat["seed"])==seed and int(stat["clusters"])==len(levels)
            assert int(stat["draws"])==4000 and int(stat["omitted"])==4000-len(common)
            check(stat["estimate"],mean(float(results[m,"all"][name]) for m in MODELS))
            low,high=percentiles([float(row[name]) for row in common])
            check(stat["low"],low)
            check(stat["high"],high)
    assert not fit and not box and not contrasts


def verify(out,draws):
    scenes,people,_,models,_=issuance(out)
    unchanged=inputs(out,scenes,people)
    sets={"all":{s["word"] for s in scenes.values()},"A":{"paper","computer","transistors","Typhoon","plants"}}
    sets["B"]=sets["all"]-sets["A"]
    assert sets["B"]=={"Lines","Triangles","Squares","Pentagons","Hexagons","shadows","steel"}
    table=index(out/"fit_summary.csv","model group")
    checks=index(out/"fit_same.csv","model")
    costs=index(out/"fit_cost.csv","model render rule")
    panels={"box":{},"fit":{}}
    streams={tag:iter(rows(out/f"{name}_hand.csv.gz")) for tag,name in (("box","writer"),("fit","fit"))}
    for m,model in models.items():
        data={}
        for tag,it in streams.items():
            data[tag]={u:[] for u in scenes}
            for u,w in itertools.product(scenes,people):
                r=next(it)
                assert (r["model"],r["uid"],r["writer"])==(m,u,w)
                val=float(r["h"])
                assert math.isfinite(val) and abs(val)<2.001
                data[tag][u].append(val)
        ctrl=checks.pop((m,))
        points=[(data["box"][u][people.index(w)],data["fit"][u][people.index(w)]) for u,w in unchanged]
        assert int(ctrl["versions"])==len(points)
        assert int(ctrl["changes"])==sum((a<0)!=(b<0) for a,b in points)
        check(ctrl["max_abs_margin_change"],max((abs(a-b) for a,b in points),default=""))
        facts=check_groups(m,data,sets,scenes,model,table)
        for tag,values in facts.items():
            panels[tag][m]=values
            cost_checks(costs,people,model,m,tag,data[tag],values["f"])
    assert all(next(it,None) is None for it in streams.values())
    assert not table and not checks and not costs
    resampling(out,scenes,people,panels,draws)
    print("All paired choices, identical-input controls, 18 subset rows, 36 budgets and 18 intervals verified.")
    if draws:
        print("All 12,000 paired draws regenerated.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path,nargs="?",default=ROOT/"results")
    parser.add_argument("--draws",action="store_true")
    if not __debug__:
        parser.error("Enable Python assertions")
    args=parser.parse_args()
    verify(args.results,args.draws)

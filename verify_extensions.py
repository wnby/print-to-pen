"""Check all auxiliary rankings with standard-library code.

Reads the original compressed margin files and per-case winners. Does not
import any inference or analysis module. Also checks word-independent facts
such as counts, placement dimensions, byte identities and precision effects.
"""
from collections import Counter, defaultdict
import csv
import gzip
import json
from math import isclose, isfinite
from pathlib import Path
import sys

from verify_search import DATA, MODELS, records, same, score

CORE = MODELS[:6]


def read_raw(root):
    out = defaultdict(dict)
    for ds,n in DATA.items():
        for r in records(root,ds+".csv.gz"):
            if r["prompt"]=="ensemble":
                out[ds,r["model"]][r["uid"]]=r
        for m in CORE:
            assert len(out[ds,m])==n
    return out


def test_metrics(row, order, outcome):
    k=(len(order)+4)//5
    for col,v in score(order,outcome,k).items():
        same(row[col],v)


def vocab(root,raw):
    base=defaultdict(dict)
    labels={ds:{r[key] for r in raw[ds,"b32"].values() for key in ("object","word")} for ds in DATA}
    for r in records(root,"vocabulary.csv.gz"):
        ds,m,i=r["dataset"],r["model"],r["uid"]
        ref=raw[ds,m][i]
        assert all(r[c]==ref[c] for c in ("word","object"))
        assert all(r[c+"_label"] in labels[ds] for c in ("blank","print","hand"))
        assert int(r["classes"])==len(labels[ds])
        assert (float(r["anchor"])<0)==(r["blank_label"]!=r["print_label"])
        assert float(r["blank_gap"])>0 and float(r["print_gap"])>0
        if r["blank_label"]==r["print_label"]:
            same(r["anchor"],r["print_gap"])
        else:
            assert -float(r["anchor"])>=float(r["print_gap"])-1e-10
        assert i not in base[ds,m]
        base[ds,m][i]=r
    done=0
    for row in records(root,"vocabulary_scores.csv"):
        tag=row["dataset"],row["model"]
        assert base[tag].keys()==raw[tag].keys()
        right=lambda r: r["blank_label"]==r["object"]
        samples=[r for r in base[tag].values() if row["sample"]=="all" or right(r)]
        outcome=[right(r) and r["hand_label"]!=r["object"] for r in samples]
        assert int(row["blank_correct"])==sum(map(right,samples))
        assert int(row["hand_to_word"])==sum(right(r) and r["hand_label"]==r["word"] for r in samples)
        def key(r):
            return dict(blank=float(r["blank_gap"]),print_gap=float(r["print_gap"]),
                        anchored=float(r["anchor"]),change=r["blank_label"]==r["print_label"])[row["method"]]
        test_metrics(row,list(map(key,samples)),outcome)
        done+=1
    assert done==96
    return done


def overlay(root,raw,prefix):
    geometry={}
    if prefix=="patch":
        for g in records(root,"patch_geometry.csv"):
            x,y,a,b,u,v=map(int,[g[k] for k in ("x0","y0","x1","y1","dx","dy")])
            assert 0<=x<a<=512 and 0<=y<b<=512 and x+a+u==512 and y+b+v==512
            overlap=max(0,min(a,512-x)-max(x,512-a))*max(0,min(b,512-y)-max(y,512-b))
            assert int(g["overlap_pixels"])==overlap
            assert 0<int(g["inside_l1"])<=int(g["total_l1"])
            assert g["uid"] not in geometry
            geometry[g["uid"]]=overlap
        assert len(geometry)==sum(DATA.values())
    data=defaultdict(dict)
    digests={}
    for m in CORE:
        for r in records(root,f"{prefix}_{m}.csv.gz"):
            ds,i=r["dataset"],r["uid"]
            initial=raw[ds,m][i]
            assert r["model"]==m and all(r[c]==initial[c] for c in ("word","object"))
            if prefix=="card":
                stamp=(r["font_size"],r["patch_sha256"])
                assert digests.setdefault(r["word"],stamp)==stamp
            assert i not in data[ds,m]
            data[ds,m][i]={**r,"blank":initial["b"],"matched":initial["p"],"outcome":initial["h"]}
    done=0
    for row in records(root,prefix+"_scores.csv"):
        tag=row["dataset"],row["model"]
        assert data[tag].keys()==raw[tag].keys()
        items=[r for i,r in data[tag].items() if float(r["blank"])>0 and
               (row["sample"]!="nonoverlap" or geometry[i]==0)]
        values=[float(r[row["method"]]) for r in items]
        y=[float(r["outcome"])<0 for r in items]
        flags=[v<0 for v in values]
        different=sum(f!=(float(r["matched"])<0) for f,r in zip(flags,items))
        test_metrics(row,values,y)
        if prefix=="card":
            assert int(row["flags"])==sum(flags)
            assert int(row["flips_from_matched"])==different
            assert int(row["false_alarms"])==sum(f and not v for f,v in zip(flags,y))
            assert int(row["missed"])==sum(v and not f for f,v in zip(flags,y))
        else:
            assert int(row["decision_gap"])==different
        done+=1
    assert done=={"card":60,"patch":144}[prefix]
    return done


def activations(root,raw):
    sets=defaultdict(dict)
    for m in CORE[:3]:
        for r in records(root,f"activation_{m}.csv.gz"):
            key=r["dataset"],m,r["dtype"],r["config"]
            assert r["model"]==m and r["uid"] not in sets[key]
            sets[key][r["uid"]]=tuple(float(r[c]) for c in ("b","p","h"))
    assert len(sets)==48
    count=Counter()
    for r in records(root,"activation.csv"):
        ds,m,a,c=r["dataset"],r["model"],r["precision"],r["vision"]+r["text"]
        cases=sets[ds,m,a,c]
        assert cases.keys()==raw[ds,m].keys()
        right=[v for v in cases.values() if v[0]>0]
        k=(len(right)+4)//5
        y=[v[2]<0 for v in right]
        same(r["n"],len(right))
        same(r["failures"],sum(y))
        for i,key in enumerate(("b","p","h")):
            same(r["full_"+key],sum(v[i]>0 for v in cases.values())/len(cases))
            if c=="QQ":
                count[a]+=sum((x[i]>0)!=(float(raw[ds,m][uid][key])>0) for uid,x in cases.items())
        for name,s in [("blank",[t[0] for t in right]),("print",[t[1] for t in right]),
                       ("midpoint",[t[0]+t[1] for t in right])]:
            same(r[name],score(s,y,k)["recall"])
        same(r["delta"],float(r["print"])-float(r["blank"]))
    print("QQ vs main sign differences:",dict(count))
    return len(sets)


def main(root):
    raw=read_raw(root)
    print("Checked vocabulary rankings:",vocab(root,raw))
    print("Checked fixed-card rankings:",overlay(root,raw,"card"))
    print("Checked activation conditions:",activations(root,raw))
    print("Checked relocation rankings:",overlay(root,raw,"patch"))


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path("results"))

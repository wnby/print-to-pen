"""Make the new-model tables from separate fixed-list and within-model results."""
import argparse
from math import isfinite
from pathlib import Path

import tables
from tables import dump, pct, read, row

NAMES={"vl":"Qwen","smol":"SmolVLM"}
DS={"scam":"SCAM","rta":"RTA"}
TITLES={"b":"Blank rank","p":"Print rank","h":"Hand rank","print_flags":"Print count",
        "hand_flags":"Hand count","flag_blank":"Flag then blank"}
CONTRASTS={"forecast":[("p","b"),("h","p"),("hand_flags","print_flags")],
           "within":[("p","b"),("p","flag_blank")]}
SLOTS=("both","A","B")
BREAK=r"\midrule"


def block(groups,key,label,rows):
    lines=groups.setdefault(key,[])
    if lines:
        lines.append(BREAK)
    for i,line in enumerate(rows):
        lines.append(row([*(label if i==0 else [""]*len(label)),*line]))


def interval(r):
    if not isfinite(r.low):
        return "--"
    return f"$[{100*r.low:.2f}, {100*r.high:.2f}]$"


def crossed(groups, keys):
    raw = read("score_source_intervals").set_index(["dataset","target","cluster"])
    assert len(raw)==4*(1+len(keys))
    for model,display in [("initial","Initial six")]+[(k,NAMES[k]) for k in keys]:
        lines=[]
        for ds,label in DS.items():
            a,b=[raw.loc[ds,model,g] for g in ("word","object")]
            assert abs(a.gap_pp-b.gap_pp)<1e-8 and abs(a.same_pp-a.other_pp-a.gap_pp)<1e-8
            assert all(int(v.valid+v.undefined)==4000 for v in (a,b))
            shifts=[f"${value:+.2f}$" for value in (a.same_pp,a.other_pp,a.gap_pp)]
            limits=[f"$[{v.low_pp:.2f}, {v.high_pp:.2f}]$" for v in (a,b)]
            lines.append([label,*shifts,*limits,int(a.undefined),int(b.undefined)])
        block(groups,"crossed",[display],lines)


def components(groups):
    split = read("component_intervals").set_index(["dataset","target","mode","side","part","cluster"])
    contrast = read("component_balance").set_index(["dataset","target","mode","cluster"])
    assert len(split)==180 and len(contrast)==20
    fmt = lambda x: f"${x:+.2f}$"
    span = lambda r: f"$[{r.low_pp:.2f},{r.high_pp:.2f}]$"
    for key,label,mode,average in [("initial","Six","individual","Pairs"),
                                  ("vl","Qwen","aggregate","Ranks"),("vl","Qwen","individual","Pairs"),
                                  ("smol","SmolVLM","aggregate","Ranks"),("smol","SmolVLM","individual","Pairs")]:
        lines = []
        for ds,title in DS.items():
            stats = []
            for part in ("tier","score"):
                own, other, gap = [split.loc[ds,key,mode,side,part,"word"].effect_pp
                                    for side in ("own","borrowed","gap")]
                assert abs(own-other-gap) < 1e-8
                stats.extend([fmt(x) for x in (own,other,gap)])
            a,b = [contrast.loc[ds,key,mode,s] for s in ("word","object")]
            assert a.valid==4000 and b.valid==4000 and a.difference_pp==b.difference_pp
            lines.append([title,*stats,fmt(a.difference_pp),span(a),span(b)])
        block(groups,"components",[label,average],lines)


def stable(groups,keys):
    cells=read("stability_cells").set_index(["model","dataset","scope"])
    scores=read("stability_scores").set_index(["model","dataset"])
    effects=read("stability_intervals").set_index(["model","dataset","cluster"])
    for key in keys:
        base=[]
        for ds,short in DS.items():
            label=[NAMES[key],short]
            results=[]
            for subset in ("selected","all"):
                c=cells.loc[key,ds,subset]
                results.append([subset.title(),int(c.n),int(c.both),int(c.only_a),
                                int(c.only_b),int(c.neither),int(c.mean_failures)])
            block(groups,"vlpairs",label,results)
            s=scores.loc[key,ds]
            rank=["uniform","recall_b","recall_print_flags","recall_p","recall_hand_flags","recall_h"]
            counts=[int(s.k),int(s.failures),int(s.hits_p)]
            w,o=[effects.loc[key,ds,h] for h in ("word","object")]
            value=("$"+f"{100*w.estimate:+.2f}$") if isfinite(w.estimate) else "--"
            assert int(w.undefined)==int(o.undefined)==0
            base.append([short,*counts,*[pct(s[k],2) if isfinite(s[k]) else "--" for k in rank],
                         value,interval(w),interval(o)])
        block(groups,"vlstable",[NAMES[key]],base)


def prefixes(groups,keys):
    quality=read("prefix_choices").set_index(["model","dataset","view"])
    scores=read("prefix_scores").set_index(["model","dataset","slot"])
    intervals=read("prefix_intervals").set_index(["model","dataset","cluster"])
    assert (len(quality),len(scores),len(intervals)) == (4*len(keys),6*len(keys),4*len(keys))
    for key in keys:
        checks=[]
        for ds,label in DS.items():
            data=[]
            for view in ("blank","hand"):
                q=quality.loc[key,ds,view]
                unknown=int(q.unresolved_ties+q.unresolved_nonties)
                assert q.ties==q.resolved_ties+q.unresolved_ties and q.n>=q.first_choice+q.extended
                data.append([view.title(),int(q.n),int(q.first_choice),int(q.extended),
                             int(q.ties),int(q.resolved_ties),int(q.changed_nonties),unknown])
            block(groups,"vlprefix",[NAMES[key],label],data)
            events=[]
            for slot in ("A","B","strict"):
                a=scores.loc[key,ds,slot]
                assert a.forced+a.gained-a.lost==a.failures and a.possible>=a.failures
                rates=[pct(a[k],2) if isfinite(a[k]) else "--" for k in
                       ("uniform","recall_b","recall_print_flags","recall_p","recall_hand_flags","recall_h")]
                events.append(["Both" if slot=="strict" else slot,int(a.forced),int(a.gained),int(a.lost),
                               int(a.failures),int(a.possible),*rates])
            block(groups,"vlanswers",[NAMES[key],label],events)
            a=scores.loc[key,ds,"strict"]
            w,o=[intervals.loc[key,ds,group] for group in ("word","object")]
            shift=("$"+f"{100*w.estimate:+.2f}$" if isfinite(w.estimate) else "--")
            checks.append([label,int(a.k),int(a.hits_p),int(a.hits_b),shift,
                           interval(w),interval(o),int(w.undefined),int(o.undefined)])
        block(groups,"vlanswerci",[NAMES[key]],checks)


def make(keys,stage_one=False):
    groups={}
    main=[]
    for prefix in keys:
        model=NAMES[prefix]
        first=read(prefix+"_screen_yield").set_index(["dataset","slot"])
        assert len(first)==6
        if not stage_one:
            values=read(prefix+"_scores").set_index(["dataset","scope","slot","rule"])
            effects=read(prefix+"_intervals").set_index(["dataset","scope","cluster","test","control"])
            orders=read(prefix+"_quality").set_index(["dataset","view"])
            assert (len(values),len(effects),len(orders))==(60,20,6)
        for ds,dataset in DS.items():
            label=[model,dataset]
            observed=[]
            for s in SLOTS:
                r=first.loc[ds,s]
                observed.append(["Mean" if s=="both" else s,int(r.checked),int(r.prompts),int(r.correct_blank),
                                 int(r.hits),pct(r.precision,2)])
            block(groups,"vlscreen",label,observed)
            if stage_one:
                continue
            outer,inner=[],[]
            for s in SLOTS:
                def entry(domain,key):
                    return values.loc[ds,domain,s,key]
                ref=entry("forecast","p")
                local=entry("within","p")
                assert ref.hits==first.loc[(ds,s),"hits"] and ref.k==first.loc[(ds,s),"checked"]
                assert local.k==(int(local.n)+4)//5 and local.failures==ref.failures
                if s=="both":
                    if ds=="scam" and main:
                        main.append(BREAK)
                    main.append(row([model if ds=="scam" else "",dataset,
                                    f"{int(ref.hits)}/{int(ref.failures)}",
                                    *[pct(entry("forecast",k).recall,2) for k in ("p","b","h")]]))
                outer.append(["Mean" if s=="both" else s,int(ref.n),int(ref.k),int(ref.failures),
                             *[pct(entry("forecast",k).recall,2)
                               for k in ("uniform","b","print_flags","p","hand_flags","h")]])
                inner.append(["Mean" if s=="both" else s,int(local.n),int(local.k),int(local.failures),
                             *[pct(entry("within",k).recall,2) for k in ("b","flag","flag_blank","p")],
                             f"{local.hits:.2f}",pct(local.precision,2)])
            block(groups,"vlforecast",label,outer)
            block(groups,"vlwithin",label,inner)
            for scope,comparisons in CONTRASTS.items():
                diffs=[]
                for test,control in comparisons:
                    x,y=[effects.loc[ds,scope,g,test,control] for g in ("word","object")]
                    assert abs(x.estimate-y.estimate)<1e-10
                    assert int(x.valid+x.undefined)==4000 and int(y.valid+y.undefined)==4000
                    names=[TITLES[test],TITLES[control]] if scope=="forecast" else ["Print",{"b":"Blank","flag_blank":"Flag then blank"}[control]]
                    diffs.append([*names,"$"+f"{100*x.estimate:+.2f}$",interval(x),interval(y),
                                 int(x.undefined),int(y.undefined)])
                block(groups,"vl"+scope+"ci",label,diffs)
            by_view=[]
            for view in ("blank","print","hand"):
                q=orders.loc[ds,view]
                assert q.correct+q.zero+q.negative==q.n and q.prompts==2*q.n
                by_view.append([view.title(),int(q.n),int(q.correct),int(q.negative),int(q.zero),
                               int(q.a_correct),int(q.b_correct),int(q.a_zero),int(q.b_zero),
                               int(q.opposite),int(q.different),f"{int(q.ab_top)}/{int(q.prompts)}"])
            block(groups,"vlorders",label,by_view)
        if prefix=="smol" and not stage_one:
            tokens=read("smol_tokens").set_index(["dataset","tokens"])
            assert len(tokens)==4
            for ds,dataset in DS.items():
                shown=[]
                for t,name in [("space","Leading space"),("bare","Bare")]:
                    r=tokens.loc[ds,t]
                    shown.append([name,int(r.k),int(r.hits),int(r.failures),pct(r.recall,2),
                                  int(r.changed),int(r.ab_top),int(r.prompts)])
                block(groups,"vltokens",[dataset],shown)
    if not stage_one:
        groups["vlmain"]=main
        stable(groups,keys)
        if len(keys)>1 or (tables.RES/"score_source_intervals.csv").exists():
            crossed(groups,keys)
        if (tables.RES/"component_intervals.csv").exists():
            components(groups)
        if (tables.RES/"prefix_choices.csv").exists():
            prefixes(groups,keys)
    for tab,lines in groups.items():
        dump(tab,lines)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--out",type=Path,default=Path("paper/tables"))
    p.add_argument("--screen-only",action="store_true")
    p.add_argument("--qwen-only",action="store_true")
    args=p.parse_args()
    tables.RES,tables.OUT=args.results,args.out
    make(["vl"] if args.qwen_only else list(NAMES),args.screen_only)

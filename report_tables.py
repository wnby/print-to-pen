"""Generate the decision and supplementary tables from score ledgers."""
import argparse
import json
from pathlib import Path
import tables as out
from tables import DS, DISPLAY, PANELS, em, pct, row, read, dump

PRIMARY = PANELS[0][1]
ALL = PRIMARY + PANELS[1][1]
PANEL_NAMES = {"main":"Initial six", "extra":"Additional three"}
DS_CODE = {"scam":"SCAM","rta":"RTA"}


def group(fn, cols, models=PRIMARY):
    lines = []
    for ds in DS:
        if lines:
            lines += [r"\midrule"]
        lines += [r"\multicolumn{"+str(cols)+r"}{@{}l}{\textit{"+out.LONG[ds]+r"}} \\"]
        for m in models:
            fields = [DISPLAY[m]] + fn(ds,m)
            assert len(fields)==cols,(m,len(fields),cols)
            lines.append(row(fields))
    return lines


def mathnum(x):
    return "$"+x+"$"


def ci(c):
    return mathnum(f"[{100*c.low:.2f}, {100*c.high:.2f}]")


def order_limits():
    rows=read("ordering").set_index(["dataset","model"])
    def cases(ds,m):
        x=rows.loc[ds,m]
        v=[int(x[c]) for c in ("k","min_hits","max_hits","cap_hits","tier_hits","print_hits",
                              "slots_changed","found","lost")]
        v+=[f"{x.gap_flags_pp:.2f}",f"{x.gap_order_pp:.2f}",int(x.forced_inversions),
            pct(x.max_auc,1),pct(x.print_auc,1)]
        return v
    dump("ordering",group(cases,15))


def basic():
    b = read("binary").query('prompt=="ensemble"').set_index(["dataset","model"])
    full = read("ranking")
    all_r = full.set_index(["dataset","model","prompt","sample","method"]).sort_index()
    main = full.query('prompt=="ensemble" and sample=="own"')
    idx = main.set_index(["dataset","model","method"]).sort_index()

    def endpoints(ds,m):
        c = b.loc[ds,m]
        s = idx.loc[ds,m,"print"]
        return [pct(c[v],2) for v in ["full_b","full_p","full_h","flip_rate",
                     "flag_rate","flag_recall","flag_precision"]]+[
                     pct(s[v],2) for v in ["precision","ceiling","auroc","ap"]]
    dump("endpoints",group(endpoints,12))

    def prompts(ds,m):
        fields = []
        for prm, sample in [("ensemble","common"),("single","own"),("single","common")]:
            p = all_r.loc[ds,m,prm,sample,"print"]
            alt = all_r.loc[ds,m,prm,sample,"blank"]
            fields += [int(p.n),int(p.failures),pct(alt.recall),pct(p.recall)]
        return fields
    dump("prompts",group(prompts,13))

    def controls(ds,m):
        names = ["area","shift","generic","flag_blank","print","midpoint",
                 "x25","x50","x75","transfer_ls","transfer_logit"]
        return [pct(idx.loc[ds,m,k].recall,2) for k in names]
    dump("controls",group(controls,12))

    match = read("concordance").query('prompt=="ensemble" and width==0.1')
    match = match.set_index(["dataset","model","hold"]).sort_index()
    def matching(ds,m):
        fields = []
        for sub in ("word","object"):
            c=match.loc[ds,m,sub]
            fields += [int(c.groups),int(c.pairs),pct(c.blank),pct(c.generic),pct(c["print"]),pct(c.print_macro)]
        return fields
    dump("pairing",group(matching,13))

    dec = read("decisions").query('prompt=="ensemble"').set_index(["dataset","model"])
    def coarse(ds,m):
        c = dec.loc[ds,m]
        return [pct(idx.loc[ds,m,v].recall) for v in
                ("flag25","flag50","flag75","flag","two","vote","tree","source_flag")] + [
                    int(c.best_source_percent), int(c.reversals), int(c.mismatches), f"{c.mean_calls:.2f}"]
    dump("coarse",group(coarse,13))

    v = read("vocabulary_scores").set_index(["dataset","model","sample","method"]).sort_index()
    def vocab(ds,m):
        c = v.loc[ds,m,"all","blank"]
        return [int(c.blank_correct),int(c.failures),int(c.hand_to_word)] + [
            pct(v.loc[ds,m,s,k].recall,2) for s in ("all","verified")
            for k in ("blank","print_gap","change","anchored")]
    dump("vocabulary",group(vocab,12))
    vci=read("vocabulary_intervals").query('model=="macro" and metric=="recall"')
    vci=vci.set_index(["dataset","sample","comparison","cluster"]).sort_index()
    rows=[]
    for sample in ("all","verified"):
        if rows:
            rows.append(r"\midrule")
        for j,(k,title) in enumerate([("blank","Blank gap"),("print_gap","Print gap"),("change","Change")]):
            f=[("All" if sample=="all" else "Verified") if j==0 else "",title]
            for ds in DS:
                c=vci.loc[ds,sample,"anchored-"+k]
                f += [mathnum(f"{100*c.loc['word','estimate']:+.2f}"),ci(c.loc["word"]),ci(c.loc["object"])]
            rows.append(row(f))
    dump("vocabci",rows)

    ac = read("activation").set_index(["dataset","model","precision","vision","text"]).sort_index()
    def sensitivity(ds,m):
        fields = []
        for pr in ("fp32","amp"):
            for v,t in [("G","G"),("G","Q"),("Q","G"),("Q","Q")]:
                c = ac.loc[ds,m,pr,v,t]
                fields += [mathnum(f"{c.delta*100:.2f}")]
        return fields
    dump("acdelta",group(sensitivity,9,("b32","b16","l14")))

    ref=read("reference_check").query('precision=="fp32" and vision=="Q" and text=="Q"')
    def acc(ds,m):
        if ds=="scam":
            old=ref[ref.model.eq(m)&ref.dataset.eq(ds)].set_index("view")
            fields=[f"{old.loc[v,'table6_percent']:.2f}" for v in ("b","p","h")]
        else:
            fields=["--"]*3
        for v,t in [("G","G"),("G","Q"),("Q","G"),("Q","Q")]:
            c = ac.loc[ds,m,"fp32",v,t]
            fields += [pct(c.full_b,2),pct(c.full_p,2),pct(c.full_h,2)]
        return fields
    dump("accuracy",group(acc,16,("b32","b16","l14")))

    fits=read("transfer").query('prompt=="ensemble"').set_index(["dataset","model"])
    lines=[]
    for m in PRIMARY:
        cells = [DISPLAY[m]]
        for ds in DS:
            f = fits.loc[ds,m]
            cells.extend([int(f.source_n),f"{f.alpha:.3f}",mathnum(f"{f.logit_b:.1f}"),
                          mathnum(f"{f.logit_p:.1f}"),mathnum(f"{f.intercept:.2f}")])
        lines.append(row(cells))
    dump("fits",lines)


def cards():
    t = read("card_scores").set_index(["dataset","model","method"]).sort_index()
    def rows(ds,m):
        a = t.loc[ds,m,"card"]
        return [pct(t.loc[ds,m,k].recall,2) for k in ("blank","empty","mirrored","card","matched")]+[
            int(a["flags"]),int(a.false_alarms),int(a.missed),int(a.flips_from_matched),pct(a.auroc),pct(a.ap)]
    dump("cards",group(rows,12))
    x = read("card_intervals").query('metric=="recall" and model=="macro"')
    x = x.set_index(["dataset","cluster","comparison"]).sort_index()
    rows=[]
    for k in ("blank","empty","mirrored","matched"):
        fields=[k.capitalize()]
        for ds in DS:
            w=x.loc[ds,"word","card-"+k]
            o=x.loc[ds,"object","card-"+k]
            fields += [mathnum(f"{100*w.estimate:+.2f}"),ci(w),ci(o)]
        rows.append(row(fields))
    dump("cardci",rows)


def patches():
    data=read("patch_scores").set_index(["dataset","model","sample","method"]).sort_index()
    def rows(ds,m):
        cells=[pct(data.loc[ds,m,"all",k].recall,2) for k in
               ("blank","matched","aligned","flipped","moved","background")]
        cells+=[int(data.loc[ds,m,"all","aligned"].decision_gap)]
        cells+=[int(data.loc[ds,m,"nonoverlap","aligned"].n)]
        cells+=[pct(data.loc[ds,m,"nonoverlap",k].recall,2) for k in ("aligned","moved","background")]
        return cells
    dump("patches",group(rows,12))
    x=read("patch_intervals").query('metric=="recall" and model=="macro"')
    x=x.set_index(["dataset","comparison","cluster"]).sort_index()
    rows=[]
    for name,desc in [("aligned-matched",r"Rebuild $-$ paired"),("aligned-flipped",r"Rebuild $-$ mirror"),
                      ("aligned-moved",r"Rebuild $-$ moved"),("aligned-blank",r"Rebuild $-$ blank"),
                      ("moved-background",r"Moved $-$ background"),("difference-of-gains","Difference of gains")]:
        fields=[desc]
        for ds in DS:
            c=x.loc[ds,name]
            fields += [mathnum(f"{100*c.loc['word','estimate']:+.2f}"),ci(c.loc["word"]),ci(c.loc["object"])]
        rows.append(row(fields))
    dump("patchci",rows)


def letters():
    values=read("letter_scores").set_index(["dataset","model","method"]).sort_index()
    measures=("blank","print","upright","reverse","glyph","mirror")
    rows=[]
    for m in (*PRIMARY,"macro"):
        if m=="macro":
            rows.append(r"\midrule")
        fields=["Mean" if m=="macro" else DISPLAY[m]]
        for ds in DS:
            for k in measures:
                group=PRIMARY if m=="macro" else [m]
                fields.append(pct(sum(values.loc[ds,x,k].recall for x in group)/len(group),2))
        rows.append(row(fields))
    dump("letters",rows)
    t=read("letter_intervals").query('model=="macro"').set_index(
        ["dataset","comparison","cluster"]).sort_index()
    rows=[]
    for key,label in [("order","U $-$ R"),("orientation","U $-$ G"),
                      ("difference","G $-$ R"),("interaction","U $-$ R $-$ G $+$ M"),
                      ("reflection","U $-$ M"),("paired","U $-$ paired"),("blank","U $-$ blank")]:
        if key=="reflection":
            rows.append(r"\midrule")
        cells=[label]
        for ds in DS:
            q=t.loc[ds,key]
            cells += [mathnum(f"{100*q.loc['word','estimate']:+.2f}"),ci(q.loc["word"]),ci(q.loc["object"])]
        rows.append(row(cells))
    dump("letterci",rows)


def pilot_pairs():
    pools=read("pilot_pair")
    assert len(pools)==100
    labels={"adj7":"Adjacent 7", "toward7":"Toward 7", "toward10":"Toward 10",
            "stop2":"Stop at two", "sample":"Sample"}
    panels={"main":"Initial six", "extra":"Additional three", "conv":"ConvNeXt"}
    lines=[]
    for panel in panels:
        if lines:
            lines.append(r"\midrule")
        for j,method in enumerate(labels):
            data=[panels[panel] if j==0 else "",labels[method]]
            for ds in DS:
                x=pools[pools.panel.eq(panel)&pools.dataset.eq(ds)&pools.method.eq(method)]
                assert x.model.nunique()==len(x)=={"main":6,"extra":3,"conv":1}[panel]
                data += [pct(x.recall.mean(),2),f"{x.per_case.mean():.2f}",f"{x.rounds.mean():.2f}",
                         f"{x.mass.mean():.2f}",mathnum(f"{x.sample_gain_pp.mean():+.2f}") if method!="sample" else "---"]
            lines.append(row(data))
    dump("pilotpair",lines)


def grid():
    ra = read("grid_ranking")
    base = ra[ra.pct.eq(20)]
    depth = read("grid_depth")
    costs = depth[(depth.pct==20) & (depth.depth==5)]
    pilots = read("pilot")
    sampled = read("split_pilot").query("a == 32 and variant == 'calibrated'")
    neighbors = read("pilot_pair").query("method == 'adj7'")
    rows=[]
    new=[]
    for panel, models in PANELS:
        if rows:
            rows.append(r"\midrule")
            new.append(r"\midrule")
        for m in (*models, "mean"):
            mean = m=="mean"
            if mean:
                rows.append(r"\cmidrule(l){2-13}")
                new.append(r"\cmidrule(l){2-13}")
            cells=[em(PANEL_NAMES[panel]) if mean else DISPLAY[m]]
            alternative=cells.copy()
            for ds in DS:
                def sub(df):
                    part=df[df.dataset.eq(ds)&df.panel.eq(panel)]
                    assert part.model.nunique()==len(models)
                    return part if mean else part[part.model.eq(m)]
                g = sub(base).groupby("method").recall.mean()
                nd=2 if mean else 1
                cells += [pct(g["full"],nd),pct(g["four"],nd),pct(g["search"],nd),
                          f"{sub(costs).per_case.mean():.2f}",
                          pct(sub(sampled).recall.mean(),nd),f"{sub(sampled).per_case.mean():.2f}"]
                alternative += [pct(g["search"],nd),f"{sub(costs).per_case.mean():.2f}",
                                pct(sub(neighbors).recall.mean(),nd),f"{sub(neighbors).per_case.mean():.2f}",
                                pct(sub(sampled).recall.mean(),nd),f"{sub(sampled).per_case.mean():.2f}"]
            rows.append(row(cells))
            new.append(row(alternative))
    dump("decision",rows)
    dump("pilotmain",new)
    r=base.set_index(["dataset","model","method"]).sort_index()
    path=read("grid_paths").set_index(["dataset","model"])
    def raw(ds,m):
        c=path.loc[ds,m]
        src=r.loc[ds,m,"source"]
        opt=r.loc[ds,m,"oracle"]
        search=r.loc[ds,m,"search"]
        return [int(c.n),int(c.failures),int(c.full_yes),int(c.reversed),int(c.wrong_bin),
                int(src.j),int(opt.j),pct(opt.recall),pct(r.loc[ds,m,"first"].recall),
                pct(r.loc[ds,m,"count"].recall),pct(r.loc[ds,m,"print"].recall),
                pct(search.recall),pct(search.auroc)]
    dump("paths",group(raw,14,ALL))
    by=ra.groupby(["panel","dataset","pct","method"]).recall.mean()
    cost=depth[depth.depth.eq(5)].groupby(["panel","dataset","pct"]).per_case.mean()
    levels=depth[depth.pct.eq(20)].groupby(["panel","dataset","depth"])[["recall","per_case"]].mean()
    for target in ["cost","budgets"]:
        rows=[]
        for panel,_ in PANELS:
            if rows:
                rows.append(r"\midrule")
            for ds in DS:
                cells=[PANEL_NAMES[panel],DS_CODE[ds]]
                for j,pct0 in enumerate((5,10,20,40,60,80)):
                    if target=="cost":
                        c=levels.loc[panel,ds,j]
                        cells += [pct(c.recall),f"{c.per_case:.2f}"]
                    else:
                        cells += [pct(by.loc[panel,ds,pct0,"search"]),f"{cost.loc[panel,ds,pct0]:.2f}"]
                rows.append(row(cells))
        dump(target,rows)

    ints=read("grid_intervals").query('model=="macro" and metric=="recall"')
    ints=ints.set_index(["panel","dataset","comparison","cluster"]).sort_index()
    rows=[]
    for panel,_ in PANELS:
        if rows:
            rows.append(r"\midrule")
        for j, (k,n) in enumerate([("full","Full"),("quarter","Quarter"),("four","Four"),("source","Source"),
                                    ("print","Margin"),("first","First")]):
            cells=[PANEL_NAMES[panel] if j==0 else "",n]
            for ds in DS:
                s=ints.loc[panel,ds,"search-"+k]
                cells += [mathnum(f"{100*s.loc['word','estimate']:+.2f}"),ci(s.loc["word"]),ci(s.loc["object"])]
            rows.append(row(cells))
    dump("searchci",rows)
    avg=pilots.groupby(["panel","dataset","pilot"]).mean(numeric_only=True)
    rows=[]
    for panel,_ in PANELS:
        if rows:
            rows.append(r"\midrule")
        for j,m in enumerate((16,64,128)):
            cells=[PANEL_NAMES[panel] if not j else "",m]
            for ds in DS:
                c=avg.loc[panel,ds,m]
                cells += [pct(c.recall,2),pct(c.sd,2),f"{c.per_case:.2f}",pct(c.mean_abs_gap,2),
                          pct(c.mean_bound,2)]
            rows.append(row(cells))
    dump("pilots",rows)


def two_rounds():
    r=read("two_rounds").set_index(["dataset","model"])
    pilot=read("pilot").set_index(["dataset","model","pilot"]).sort_index()
    single=read("grid_ranking").query("pct==20 and method=='source'").set_index(["dataset","model"])
    def one(ds,m):
        s=r.loc[ds,m]
        return [pct(single.loc[ds,m].recall,1),*[pct(pilot.loc[ds,m,j].recall,1) for j in (64,128)],
                int(s.source_first),int(s.source_second),pct(s.source_recall,1),f"{s.source_per_case:.2f}",
                pct(s.deterministic_recall,2),pct(s.hindsight_recall,2),f"{s.hindsight_per_case:.2f}",
                pct(s.sample_recall,2),f"{s.sample_per_case:.2f}",mathnum(f"{s.gap_pp:+.2f}" if abs(s.gap_pp)>=.005 else r"\approx 0")]
    dump("tworounds",group(one,14,ALL))
    rows=[]
    for m in ALL:
        if m==PANELS[1][1][0]:
            rows.append(r"\midrule")
        v=[DISPLAY[m]]
        for ds in DS:
            s=r.loc[ds,m]
            v+=[int(s.cutoff),int(s.code_changes),f"{s.adj_mass:.2f}",f"{s.adj_per_case:.2f}",
                pct(s.adj_recall,2),mathnum(f"{s.adj_gap_pp:+.2f}" if abs(s.adj_gap_pp)>.0001 else "0.00")]
        rows.append(row(v))
    dump("adjacent",rows)


def splits():
    f = read("split_comparisons")
    s = read("split_pilot")
    costs = f.set_index(["dataset","model","rule"]).sort_index()
    sample = s.query('a==32 and variant=="calibrated"').set_index(["dataset","model"]).sort_index()

    def one(ds,m):
        base = costs.loc[ds,m,"full"]
        pick = sample.loc[ds,m]
        cells = [f"{costs.loc[ds,m,k]['per_case']:.2f}" for k in
                 ("full","half","quarter","source","least")]
        return cells + [em(f"{pick.per_case:.2f}"), pct(pick.saved), f"{pick.rounds:.1f}",
                        pct(base.recall,2), pct(pick.recall,2), pct(pick.abs_gap,2),
                        pct(base.reversals/base.failures,2)]
    dump("split",group(one,13,ALL))
    rows = []
    for panel, models in PANELS:
        if rows:
            rows.append(r"\midrule")
        for j,(name,a) in enumerate([("empirical",32),("calibrated",16),("calibrated",32),
                                     ("calibrated",64),("calibrated",128)]):
            cells = [PANEL_NAMES[panel] if j==0 else "", str(a) if name=="calibrated" else "32 (plain)"]
            for ds in DS:
                u = s[(s.a==a)&s.panel.eq(panel)&s.dataset.eq(ds)&s.variant.eq(name)]
                assert len(u)==len(models)
                v = u.mean(numeric_only=True)
                cells += [f"{v.per_case:.2f}",pct(v.saved),pct(v.under,2),pct(v.prefix_under,2),
                          pct(v.abs_gap,2)]
            rows.append(row(cells))
    dump("splitcontrol",rows)


def exact():
    data=read("exact_summary")
    data["full"]=data.full_calls/data.n
    data["cert"]=data.certificate/data.n
    data["raw"]=data.sample_calls/data.n
    data["reviews"]=data.k/data.n
    base=data[data.a.eq(32)].set_index(["dataset","model"])
    def by_model(ds,m):
        r=base.loc[ds,m]
        return [f"{r.full:.2f}",f"{r.cert:.2f}",em(f"{r.per_case:.2f}"),f"{100*r.saved:.2f}",
                f"{r.rounds:.1f}",pct(r.at_full),pct(r.fallback),pct(r.over),pct(r.exceeds_small_bound),
                f"{r.raw:.2f}",f"{r.sample_changed:.1f}",f"{r.shifted_mass:.2f}"]
    dump("verified",group(by_model,13,ALL))
    compact,stress=[],[]
    for p,models in PANELS:
        if compact:
            compact.append(r"\midrule")
            stress.append(r"\midrule")
        for ds in DS:
            label=("Six" if p=="main" else "Three")+", "+DS_CODE[ds]
            v=data[data.panel.eq(p)&data.dataset.eq(ds)&data.a.eq(32)].mean(numeric_only=True)
            compact.append(row([label,"1.00",f"{v.full+v.reviews:.2f}",em(f"{v.per_case+v.reviews:.2f}"),
                                f"{v.raw+v.reviews:.2f}",f"{v.shifted_mass:.2f}"]))
        # The second table reports the two collections next to each other.
        for a in (16,32,64,128):
            cells=["Six" if p=="main" else "Three",a]
            for ds in DS:
                t=data[data.panel.eq(p)&data.dataset.eq(ds)&data.a.eq(a)]
                assert len(t)==len(models) and t.max_error.max()==0
                v=t.mean(numeric_only=True)
                cells.extend([f"{v.per_case:.2f}",pct(v.saved),pct(v.at_full),pct(v.fallback),
                              f"{v.rounds:.1f}"])
            stress.append(row(cells))
    dump("certcost",compact)
    dump("exactsize",stress)


def accounting():
    fixed = read("exact_fixed")
    costs = read("filter_costs").query("a == 32")
    rows = []
    for panel, models in PANELS:
        if rows:
            rows.append(r"\midrule")
        for ds in DS:
            f = fixed[fixed.dataset.eq(ds)&fixed.panel.eq(panel)]
            t = costs[costs.dataset.eq(ds)&costs.panel.eq(panel)]
            assert len(f) == len(models)*6 and len(t) == len(models)
            values = ["Six" if panel=="main" else "Three", DS_CODE[ds]]
            values += [f"{f[f['first'].eq(j)].per_case.mean():.2f}" for j in (1,2,4,8,16,32)]
            values += [f"{(t[field]/t.n).mean():.2f}" for field in
                       ("source_calls","best_calls","certificate")]
            values += [em(f"{t.per_case.mean():.2f}")]
            rows.append(row(values))
    dump("account",rows)


def confirmation():
    data=read("confirmation_summary").set_index("dataset")
    intervals=read("confirmation_intervals").set_index(["dataset","control"])
    direct=read("confirmation_live").set_index(["dataset","method"])
    ranks, contrasts, costs, observed = [], [], [], []
    for ds in DS:
        r=data.loc[ds]
        label=DS_CODE[ds]
        ranks.append(row([label]+[int(r[n]) for n in ("n","k","failures","flags","overlap")]+
                         [pct(r[n],2) for n in ("coverage","blank","flag","flag_blank")]+
                         [em(pct(r["print"],2))]+[pct(r[n],2) for n in ("four","full","sample_recall")]))
        cells=[label]
        for field in ("blank","flag_blank"):
            e=intervals.loc[ds,field]
            assert e.draws == 4000 and e.cluster=="word"
            cells.extend([mathnum(f"{100*e.estimate:+.2f}"),ci(e)])
        contrasts.append(row(cells))
        costs.append(row([label,int(r.reversals),int(r.certificate),f"{r.minimum:.2f}",
            f"{r.full_per_case:.2f}",f"{r.sample_per_case:.2f}",em(f"{r.filter_per_case:.2f}"),
            pct(r.at_full),pct(r.fallback),f"{r.max_filter_error:.0f}",
            f"{r.sample_changed:.1f}",f"{r.mass:.2f}",pct(r.abs_gap,2)]))
        assert r.max_filter_error==0 and r.pilot_draws==256
        if observed:
            observed.append(r"\midrule")
        for name,method in (("Blank","blank"),("Search","full"),("Sample","sample"),("Filter","filter")):
            s=direct.loc[ds,method]
            blank=method=="blank"
            cells=[label,name,"---" if blank else int(s["first"]),int(s.calls),int(s.rounds),
                   "---" if blank else pct(s.recall,2),
                   "---" if blank else f"{s.mass_from_full:.3f}",int(s.sign_differences),
                   f"{1e6*s.max_margin_drift:.3f}"]
            observed.append(row(cells))
    for name,body in [("othermodel",ranks),("otherci",contrasts),("othercost",costs),("otherlive",observed)]:
        dump(name,body)


def settings():
    specs=json.loads((out.RES/"trace_inputs.json").read_text(encoding="utf8"))["processor_files"]
    names={**DISPLAY,"conv":"ConvNeXt-Base","meta32":"MetaCLIP B/32",
           "oc_b32":"OpenAI B/32","oc_b16":"OpenAI B/16","oc_l14":"OpenAI L/14"}
    items=[]
    for panel,keys in [("Initial",PRIMARY),("Additional",PANELS[1][1]),("Timing only",("meta32",)),
                       ("Separate",("conv",)),("Activation",("oc_b32","oc_b16","oc_l14"))]:
        if items and panel!="Separate":
            items.append(r"\midrule")
        for j,k in enumerate(keys):
            x=specs[k]
            repo=x["repo"]
            rev=x["revision"]
            target="https://huggingface.co/"+repo+"/tree/"+rev
            label=r"\href{"+target+r"}{\texttt{"+repo.replace("_",r"\_")+"}}"
            code={"siglip":"S","siglip2":"S2"}.get(k,"C" if "settings" in x else "O")
            items.append(row([panel if j==0 else "",names[k],label,r"\texttt{"+rev[:10]+"}",code]))
    dump("settings",items)


def timing():
    t = read("timing_pools").set_index(["dataset","model","rank"])
    names = {**DISPLAY, "meta32":"MetaCLIP B/32"}
    rows = []
    for ds in DS:
        if rows:
            rows.append(r"\midrule")
        rows.append(r"\multicolumn{15}{@{}l}{\textit{"+out.LONG[ds]+r"}} \\")
        for m,rank in [(k,"cached") for k in [*ALL,"meta32"]] + [("meta32","recomputed")]:
            if m=="meta32" and rank=="cached":
                rows.append(r"\cmidrule(l){2-15}")
            r=t.loc[ds,m,rank]
            label=names[m] if rank=="cached" else "B/32, fresh rank"
            values=[label,int(r.n),int(r.failures)]
            for measure,nd in (("per_case",2),("rounds",1),("recall",2)):
                scale=100 if measure=="recall" else 1
                for policy in ("full","sample"):
                    values.append(f"{scale*r['mean_'+policy+'_'+measure]:.{nd}f}")
            values += [pct(r.mean_abs_gap,2),f"{r.median_full_seconds:.3f}",f"{r.median_sample_seconds:.3f}",
                       f"{r.median_ratio:.3f}",f"{r.aggregate_ratio:.3f}",int(r.faster)]
            assert len(values)==15
            rows.append(row(values))
    dump("timed",rows)


def review():
    cells = read("review_coverage").set_index(["dataset","model","coverage"])
    separate = read("review_prices")
    shared = read("budget_allocation")
    prices = ["1","2","5","10","20","50","limit"]
    fractions = [0,40,60,80,100]

    def block(lines, ds, size):
        if lines:
            lines.append(r"\midrule")
        lines.append(r"\multicolumn{"+str(size)+r"}{@{}l}{\textit{"+out.LONG[ds]+r"}} \\")

    cover,matched,common = [],[],[]
    for ds in DS:
        block(cover,ds,15)
        for m in PRIMARY:
            c = cells.loc[ds,m,0]
            values = [DISPLAY[m], int(c.n), int(c.k), int(c.failures)]
            values += [pct(cells.loc[ds,m,j].recall,2) for j in fractions]
            for frac in (40,100):
                t = cells.loc[ds,m,frac]
                values += [int(t.prints), int(t.extra), f"{t.threshold:.2f}" if t.extra else "--"]
            assert len(values)==15
            cover.append(row(values))
        block(matched,ds,8)
        block(common,ds,8)
        for m in fractions:
            full = [str(m)]
            sep = [str(m)]
            for price in prices:
                subset = shared[(shared.dataset==ds)&(shared.coverage==m)&(shared.price==price)]
                assert len(subset)==6
                full.append(pct(subset.recall.mean(),2))
                if m:
                    other = separate[(separate.dataset==ds)&(separate.coverage==m)&(separate.price==price)]
                    assert len(other)==6
                    sep.append(mathnum(f"{100*other.difference.mean():+.2f}"))
            if m:
                matched.append(row(sep))
            common.append(row(full))
    dump("coverage",cover)
    dump("matched",matched)
    dump("allowance",common)
    for file,labels,titles in (("review",["partial-blank","partial-print"],
                               ["40 vs. blank","40 vs. full"]),
                              ("budget",["partial-blank","partial-full","full-blank"],
                               ["40 vs. blank","40 vs. full","Full vs. blank"])):
        effects = read(file+"_intervals").set_index(["dataset","cluster","contrast"])
        rows = []
        for ds in DS:
            if rows:
                rows.append(r"\midrule")
            for j,(key,title) in enumerate(zip(labels,titles)):
                w,o = [effects.loc[ds,g,key] for g in ("word","object")]
                assert abs(w.estimate-o.estimate)<1.e-10
                cells2=[DS_CODE[ds] if not j else "",title,mathnum(f"{100*w.estimate:+.2f}"),ci(w),ci(o)]
                if file=="budget":
                    assert w.ties==0 and w.wins==o.wins
                    cells2.append(int(w.wins))
                rows.append(row(cells2))
        dump(file+"ci",rows)


def clock():
    data = read("filter_time_summary").set_index(["dataset","model"])
    labels = {**DISPLAY, "conv":"ConvNeXt"}
    rows = []
    for ds in DS:
        if rows:
            rows.append(r"\midrule")
        rows.append(r"\multicolumn{14}{@{}l}{\textit{"+out.LONG[ds]+r"}} \\")
        for m in (*ALL,"conv"):
            r = data.loc[ds,m]
            if m == "conv":
                rows.append(r"\cmidrule(l){2-14}")
            fields = [labels[m], f"{r.query_ratio:.3f}", f"{r.batch_ratio:.3f}",
                      f"{r.search_rounds:.0f}", f"{r.filter_rounds:.1f}", int(r.fallback),
                      f"{r.search_median_s:.2f}", f"{r.filter_median_s:.2f}", f"{r.median_ratio:.3f}",
                      r"\textbf{"+f"{r.time_ratio:.3f}"+"}", int(r.wins), f"{r.search_first:.3f}",
                      f"{r.filter_first:.3f}", int(r.changed_entries)]
            assert len(fields)==14
            rows.append(row(fields))
    dump("clock",rows)


def reusing():
    a=read("reuse_policies").set_index(["model","w","rule"])
    a=a.sort_index()
    b=read("reuse_first")
    c=read("reuse_intervals").set_index(["reference","axis"])
    assert len(a)==108 and len(b)==192 and len(c)==4
    methods=[("print","Print"),("blank","Blank"),("first","First writer")]
    s=a.groupby(["w","rule"]).recall.mean().unstack()
    dump("reusecurve",[row([title,*[pct(v,2) for v in s[key]]]) for key,title in methods])
    main=[]
    for m in PRIMARY:
        q=a.loc[m,32]
        x=q.loc["print"]
        trials=b.loc[b.model==m,"recall"]
        assert len(trials)==32 and abs(trials.mean()-q.loc["first","recall"])<1e-10
        wins=int((trials<x.recall-1e-10).sum())
        ties=int((abs(trials-x.recall)<=1e-10).sum())
        parts=[DISPLAY[m],int(x.n),int(x.k),f"{int(x.allowance):,}"]
        for k in ("blank","first"):
            v=q.loc[k]
            parts+=[int(v.base),int(v.extra)]
        parts += [em(pct(x.recall,2)),pct(q.loc["blank","recall"],2),pct(q.loc["first","recall"],2),
                  pct(trials.min(),2),pct(trials.max(),2),wins,ties]
        main.append(row(parts))
    dump("reusefull",main)
    comparisons=[]
    for ref,text in methods[1:]:
        cells=["Print $-$ "+text.lower(),pct(c.loc[(ref,"word"),"estimate"],2)]
        for axis in ("object","word"):
            d=c.loc[ref,axis]
            cells.extend([ci(d),int(d.omitted)])
        win=sum(a.loc[(m,32,"print"),"recall"]-a.loc[(m,32,ref),"recall"]>1e-10 for m in PRIMARY)
        comparisons.append(row([*cells,win]))
    dump("reuseinterval",comparisons)


def writer_panels():
    totals=read("writer_summary").set_index("model").loc[list(PRIMARY)]
    intervals=read("writer_intervals").set_index(["reference","axis"])
    names=("blank","flag","tier","print","prior","fixed_best","adaptive_best")
    def results(y):
        return [em(pct(y[t],2)) if t=="print" else pct(y[t],2) for t in names]
    assert len(totals)==6
    ranking=[]
    second=[]
    for m,r in totals.iterrows():
        ranking.append(row([DISPLAY[m],int(r.n),int(r.k),f"{int(r.failures):,}",*results(r)]))
        assert r.writers_scored<=32
        second.append(row([DISPLAY[m],int(r.never),int(r.varies),int(r.always),pct(r.disagree,2),
                           int(r.writers_scored),int(r.win_blank),int(r.tie_blank),int(r.win_tier),
                           int(r.tie_tier),int(r.pairs),pct(r.concord_blank,2),pct(r.concord_print,2)]))
    ranking.extend([r"\midrule",row(["Mean","--","--","--",*results(totals.mean())])])
    dump("writerlist",ranking)
    dump("writerswitch",second)
    lines=[]
    for key,title in (("blank","Print $-$ blank"),("tier","Print $-$ (flag + blank)")):
        values=intervals.loc[key]
        assert len(values)==3 and (values.draws==4000).all()
        cells=[title,pct(values.estimate.iloc[0],2)]
        for a in ("writer","object","word"):
            r=values.loc[a]
            cells.extend([int(r.clusters),f"$[{pct(r.low,2)},{pct(r.high,2)}]$",int(r.omitted)])
        lines.append(row(cells))
    dump("writerrange",lines)
    people=read("writer_individual")
    assert len(people)==192
    index=sorted(people.writer.unique())
    data=people.set_index(["writer","model"])
    def entry(w):
        ids=[w+1,f"{index[w]:04d}"]
        return ids+[int(data.loc[(index[w],m),"failures"]) for m in PRIMARY]
    counts=[row(entry(i)+entry(i+16)) for i in range(16)]
    dump("writercounts",counts)


def fits():
    rows=read("fit_summary").set_index(["model","group"]).sort_index()
    money=read("fit_cost").set_index(["model","render","rule"]).sort_index()
    delta=read("fit_intervals").set_index(["contrast","axis"]).sort_index()
    assert len(rows)==18 and len(money)==36 and len(delta)==18
    paired=[]
    for m in PRIMARY:
        r=rows.loc[m,"all"]
        assert r.box_only+r.both==r.box_failures and r.fit_only+r.both==r.fit_failures
        cells=[DISPLAY[m],*[f"{int(r[k]):,}" for k in ("versions","box_only","both","fit_only")],
               pct(r.switch_rate,2)]
        cells.extend([f"{int(r.fit_failures):,}",*[pct(r["fit_"+k],2) for k in ("blank","flag","tier","print")]])
        for k in ("blank","print","first"):
            x=money.loc[m,"fit",k]
            assert x.w==32 and x.n==r.n and x.k==r.k
            if k=="print":
                assert abs(x.recall-r.fit_print)<1e-12
            else:
                cells.append(pct(x.recall,2))
        paired.append(row(cells))
    dump("fitpairs",paired)
    methods=["blank","flag","tier","print"]
    sub=[]
    for g,title in [("A","A"),("B","B")]:
        if sub:
            sub.append(r"\midrule")
        for m in PRIMARY:
            r=rows.loc[m,g]
            assert r.k==(r.n+4)//5
            cells=[title,DISPLAY[m],int(r.n)]
            for key in ("box_","fit_"):
                cells.append(f"{int(r[key+'failures']):,}")
                cells.extend(pct(r[key+k]) if r[key+"failures"] else "--" for k in methods)
            sub.append(row(cells))
    dump("fitsets",sub)
    contrasts=[]
    for base,heading in [("blank","Blank"),("tier","F+B")]:
        if contrasts:
            contrasts.append(r"\midrule")
        for name,ref in [("fit_gain","Fit"),("change","Fit $-$ Box")]:
            t=delta.loc[name+"_"+base]
            assert t.estimate.nunique()==1 and len(t)==3 and (t.draws==4000).all()
            cells=[heading,ref,pct(t.estimate.iloc[0],2)]
            for axis in ("writer","object","word"):
                o=t.loc[axis]
                cells+= [ci(o),int(o.omitted)]
            contrasts.append(row(cells))
    dump("fitgains",contrasts)


def weighting():
    s=read("weight_recall").set_index(["dataset","omitted"]).sort_index()
    c=read("weight_budget").set_index(["dataset","w"]).sort_index()
    a=read("weight_counts").set_index(["dataset","model"]).sort_index()
    assert (len(s),len(c),len(a))==(28,7,24)
    groups={"scam":"SCAM","rta":"RTA","box":"Box","fit":"Fit"}
    rates,checks,plans=[],[],[]
    def gap(x):
        return mathnum(f"{100*x:+.2f}")
    def span(v):
        return mathnum(f"[{100*v.min():.2f},{100*v.max():.2f}]")
    for key,lab in groups.items():
        o=s.loc[key,"none"]
        names=("blank","flag","tier","print")
        cells=[lab,f"{int(o.failures):,}"]
        for method in ("model","pool"):
            cells.extend(pct(o[method+"_"+k],2) for k in names)
        rates.append(row(cells))
        left=s.loc[key].drop("none")
        assert len(left)==6
        vals=[lab]
        for k in ("blank","tier"):
            sign=a.loc[key]["gain_"+k]
            vals.append(int((sign>1.e-10).sum()))
            for method in ("model","pool"):
                f=method+"_gain_"+k
                vals.extend([gap(o[f]),span(left[f])])
            vals.append(mathnum(f"{o['net_'+k]:+.0f}"))
        checks.append(row(vals))
        if key in ("box","fit"):
            for w,r in c.loc[key].iterrows():
                cells=[lab,int(w),f"{r.failures:,.2f}"]
                for field in ("model","pool"):
                    cells.extend(pct(r[field+"_"+t],2) for t in ("blank","first","print"))
                cells.extend([gap(r.pool_gain_blank),gap(r.pool_gain_first)])
                plans.append(row(cells))
    dump("weightmeans",rates)
    dump("weightrange",checks)
    dump("weightcost",plans)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--out",type=Path,default=Path("paper/tables"))
    groups={"basic":basic,"cards":cards,"patches":patches,"grid":grid,"splits":splits,
            "exact":exact,"accounting":accounting,"ordering":order_limits,"two":two_rounds,
            "settings":settings,"timing":timing,"confirmation":confirmation,"letters":letters,
            "pilot_pairs":pilot_pairs,"clock":clock,"review":review,"writers":writer_panels,"reuse":reusing,"fit":fits,"weighting":weighting}
    p.add_argument("--groups",nargs="+",choices=list(groups),default=list(groups))
    args=p.parse_args()
    out.RES,out.OUT=args.results,args.out
    for what in args.groups:
        groups[what]()

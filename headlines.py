"""Small, legible index of selected paper results, derived from the checked ledgers.

Use --verify to check both the regenerated index and the separately transcribed
claim list. This module is independent of the model and plotting packages.
"""
from pathlib import Path
from statistics import mean
import argparse
import csv
import json


def calculate(root):
    def read(name):
        with (root / (name + ".csv")).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    def rows(which, **kw):
        tmp = [r for r in which if all(r[k] == v for k,v in kw.items())]
        assert tmp, kw
        return tmp

    def avg(entries, col, count):
        assert len(entries) == count
        return mean(float(r[col]) for r in entries)

    result = {}
    ds_key = ""

    def value(name, v, scale=100, digits=2):
        key = ds_key + "." + name
        assert key not in result
        result[key] = round(scale*v, digits) if digits else int(v)

    def interval(data, contrast, name):
        ci, = rows(data, dataset=ds_key, model="macro", cluster="word", metric="recall",
                   comparison=contrast)
        for label in ("estimate","low","high"):
            value(name+"."+label+"_pp", float(ci[label]))

    binary = rows(read("binary"), prompt="ensemble")
    ranking = rows(read("ranking"), sample="own", prompt="ensemble")
    activation = rows(read("activation"),precision="fp32")
    mainci, patchci, cardci = [read(name) for name in ("intervals","patch_intervals","card_intervals")]
    scope = read("vocabulary_scores")
    grid = rows(read("grid_ranking"), pct="20")
    depth = rows(read("grid_depth"), pct="20", depth="5")
    splits = rows(read("split_pilot"), a="32", variant="calibrated")
    pilots = rows(read("pilot"), pilot="64")
    single = rows(read("ranking"), sample="own", prompt="single")
    ordering = read("ordering")
    pairs = read("two_rounds")
    pilot128 = rows(read("pilot"), pilot="128")
    letters = read("letter_scores")
    letter_ci = rows(read("letter_intervals"), model="macro", cluster="word")
    paths = read("grid_paths")
    timed = read("timing_pools")
    exact = read("exact_summary")
    confirmation = read("confirmation_summary")
    matched = read("pilot_pair")
    for ds_key in ("scam","rta"):
        ds = rows(binary, dataset=ds_key)
        value("scenes", int(ds[0]["total"]), digits=0)
        for panel,count in (("main",6),("extra",3),("conv",1)):
            group=rows(matched,dataset=ds_key,panel=panel)
            costs=avg(rows(group,method="sample"),"per_case",count)
            for policy in ("adj7","toward7","toward10","stop2","sample"):
                r=rows(group,method=policy)
                path=panel+".matched."+policy+"."
                value(path+"recall_pct",avg(r,"recall",count))
                value(path+"per_case",avg(r,"per_case",count),1)
                if policy!="sample":
                    value(path+"sample_gain_pp",avg(r,"sample_gain_pp",count),1)
                    value(path+"extra_calls",costs-avg(r,"per_case",count),1)
        value("flag_coverage_pct", avg(ds, "flag_recall", 6))
        value("flag_rate_pct", avg(ds, "flag_rate", 6))
        order = rows(ordering, dataset=ds_key)
        for name in ("gap_flags_pp","gap_order_pp"):
            value("ordering."+name,avg(order,name,6),1)
        value("ordering.unrestricted",sum(r["max_hits"]==r["cap_hits"] for r in order),digits=0)
        for model in ("b32","b16"):
            record, = rows(order,model=model)
            for key in ("slots_changed","print_hits","tier_hits","found","lost"):
                value(model+"."+key,int(record[key]),digits=0)
            shared = int(record["print_hits"])-int(record["found"])
            assert shared == int(record["tier_hits"])-int(record["lost"])
            value(model+".shared",shared,digits=0)
        for method in ("blank","print"):
            value("single."+method+"_pct", avg(rows(single,dataset=ds_key,method=method),"recall",6),100,1)
        endpoint = avg(rows(ranking,dataset=ds_key,method="print"),"recall",6)
        generic = avg(rows(ranking,dataset=ds_key,method="generic"),"recall",6)
        value("print-generic_pp",endpoint-generic,100,1)
        for method in ("upright","reverse","glyph","mirror"):
            value("letters."+method+"_pct",avg(rows(letters,dataset=ds_key,method=method),"recall",6))
        for entry in rows(letter_ci,dataset=ds_key):
            for col in ("estimate","low","high"):
                value("letters."+entry["comparison"]+"."+col+"_pp",float(entry[col]))
        follow, = rows(confirmation, dataset=ds_key)
        for name in ("n","k","failures","reversals","flags","overlap"):
            value("conv."+name,int(follow[name]),digits=0)
        for name in ("blank","print","coverage","flag","flag_blank","four","full","sample_recall"):
            value("conv."+name+"_pct",float(follow[name]))
        for name in ("full_per_case","sample_per_case","filter_per_case","minimum"):
            value("conv."+name,float(follow[name]),1)
        for r in rows(read("confirmation_intervals"),dataset=ds_key):
            for key in ("estimate","low","high"):
                value("conv.print-"+r["control"]+"."+key+"_pp",float(r[key]))
        for rank in ("cached","recomputed"):
            t, = rows(timed, dataset=ds_key, model="meta32", rank=rank)
            for col in ("median_full_seconds","median_sample_seconds","median_ratio"):
                value("time."+rank+"."+col,float(t[col]),1,3)
            value("time."+rank+".extra_total_pct",float(t["aggregate_ratio"])-1)
            for col in ("mean_full_recall","mean_sample_recall","mean_abs_gap"):
                value("time."+rank+"."+col,float(t[col]))
            value("time."+rank+".faster",int(t["faster"]),digits=0)
        for method in ("blank","flag","flag_blank","print","midpoint","x50"):
            value(method+"_pct", avg(rows(ranking,dataset=ds_key,method=method),"recall",6))
        for comparison in ("print-blank","print-flag_blank","midpoint-print"):
            interval(mainci,comparison,comparison)
        for comparison in ("aligned-moved","aligned-blank","moved-background","difference-of-gains"):
            interval(patchci,comparison,comparison)
        for comparison in ("card-blank","card-matched"):
            interval(cardci,comparison,comparison)
        for sample in ("all","verified"):
            for method in ("anchored","change"):
                v = rows(scope,dataset=ds_key,sample=sample,method=method)
                value("vocabulary."+sample+"."+method+"_pct",avg(v,"recall",6))
        for act in ("G","Q"):
            v, = rows(activation,dataset=ds_key,model="b16",vision=act,text=act)
            value("b16."+act+act+".hand_accuracy_pct",float(v["full_h"]))
        for panel,n in [("main",6),("extra",3)]:
            subset = dict(panel=panel,dataset=ds_key)
            measurement = rows(timed, **subset)
            assert len(measurement)==n
            value(panel+".faster_pools",sum(float(r["median_ratio"])<1 for r in measurement),digits=0)
            value(panel+".lower_total_time",sum(float(r["aggregate_ratio"])<1 for r in measurement),digits=0)
            reviewed = rows(exact,a="32",**subset)
            value(panel+".filter_calls_per_case",avg(reviewed,"per_case",n),1)
            value(panel+".certificate_per_case",
                  mean(int(r["certificate"])/int(r["n"]) for r in reviewed),1)
            value(panel+".sample_mass",avg(reviewed,"shifted_mass",n),1)
            for method in ("full","four","source","oracle","search","print","blank"):
                value(panel+"."+method+"_pct",avg(rows(grid,**subset,method=method),"recall",n))
            value(panel+".pilot64_pct",avg(rows(pilots,**subset),"recall",n))
            for field in ("per_case","recall"):
                value(panel+".pilot128."+field,avg(rows(pilot128,**subset),field,n),
                      100 if field=="recall" else 1)
            for field in ("adj_recall","source_recall","deterministic_recall","hindsight_recall",
                          "adj_mass","adj_per_case","source_per_case","hindsight_per_case","gap_pp"):
                value(panel+".pair."+field,avg(rows(pairs,**subset),field,n),
                      100 if field.endswith("recall") else 1)
            value(panel+".search_calls_per_case",avg(rows(depth,**subset),"per_case",n),1)
            for field,suffix,scale in (("recall","recall_pct",100),("per_case","calls_per_case",1),
                                       ("saved","saved_pct",100),("rounds","rounds",1),
                                       ("abs_gap","absolute_gap_pp",100)):
                value(panel+".split32."+suffix,avg(rows(splits,**subset),field,n),scale)
            for col in ("n","reversed","wrong_bin"):
                value(panel+"."+col,sum(int(r[col]) for r in rows(paths,**subset)),digits=0)
    count = wrong = 0
    for name in ("live","live_split"):
        report = json.loads((root/(name+".json")).read_text(encoding="utf8"))
        for ds in report.values():
            for data in ds.values():
                if isinstance(data,dict) and "bit_disagreements" in data:
                    count += data["calls"]
                    wrong += data["bit_disagreements"]
    result.update(live_questions=count,live_mismatches=wrong)
    result["pairs.rules"]=len(read("two_round_rules"))
    result["letters.palindrome_pairs"]=sum(int(r["compared"]) for r in read("letter_palindromes"))
    result["letters.equal_pairs"]=sum(int(r["equal"]) for r in read("letter_palindromes"))
    result["letters.image_scores"]=4*sum(int(r["total"]) for r in binary)
    subset=[r for r in timed if r["panel"]!="separate"]
    assert len(subset)==18
    result["timing.near_parity"]=sum(abs(float(r["median_ratio"])-1)<.001 for r in subset)
    result["timing.lower_total_time"]=sum(float(r["aggregate_ratio"])<1 for r in subset)
    result["exact.replays"]=sum(int(r["repeats"]) for r in exact)
    result["exact.case_comparisons"]=sum(int(r["n"])*int(r["repeats"]) for r in exact)
    result["exact.less_costly_pools"]=sum(float(r["saved"])>0 for r in rows(exact,a="32"))
    result["exact.max_error"]=max(float(r["max_error"]) for r in exact)
    extra=read("confirmation_live")
    result["conv.live_questions"]=sum(int(r["calls"]) for r in extra)
    result["conv.live_mismatches"]=sum(int(r["sign_differences"]) for r in extra)
    for field in ("total_queries","measured_queries","dense_endpoint_checks","dense_query_checks",
                  "endpoint_mismatches","query_mismatches"):
        result["timing."+field]=sum(int(r[field]) for r in timed if r[field]!="")
    result["matched.fewer_and_as_good"]=sum(float(r["sample_gain_pp"])<=0 and
        float(r["calls"])<float(rows(matched,model=r["model"],dataset=r["dataset"],method="sample")[0]["calls"])
        for r in matched if r["method"]=="stop2")
    for m in ("stop2","sample"):
        rr,=rows(matched,model="siglip",dataset="scam",method=m)
        result["scam.siglip."+m+"_pct"]=round(float(rr["recall"])*100,2)
    stable = read("stability_scores")
    cells = read("stability_cells")
    for prefix, decoder in (("vl", "qwen"), ("smol", "smol")):
        scores = read(prefix+"_scores")
        intervals = read(prefix+"_intervals")
        quality = read(prefix+"_quality")
        first = read(prefix+"_screen_yield")
        result[decoder+".prompts"] = sum(int(r["prompts"]) for r in quality)
        result[decoder+".ab_top"] = sum(int(r["ab_top"]) for r in quality)
        result[decoder+".initial_prompts"] = sum(int(r["prompts"]) for r in rows(first, slot="both"))
        for ds in ("scam", "rta"):
            ds_key = ds+"."+decoder
            for scope in ("forecast", "within"):
                group = rows(scores, dataset=ds, scope=scope, slot="both")
                main, = rows(group, rule="p")
                for q in ("n", "k", "failures"):
                    value(scope+"."+q, int(main[q]), digits=0)
                if scope == "forecast":
                    value("forecast.hits", float(main["hits"]), digits=0)
                for r in group:
                    value(scope+"."+r["rule"]+"_pct", float(r["recall"]))
                for r in rows(intervals, dataset=ds, scope=scope):
                    name = scope+"."+r["test"]+"-"+r["control"]
                    if r["cluster"] == "word":
                        value(name+"_pp", float(r["estimate"]))
                    for key in ("low","high"):
                        value(name+"."+r["cluster"]+"_"+key, float(r[key]))
            row, = rows(stable, model=prefix, dataset=ds)
            value("stable.failures", int(row["failures"]), digits=0)
            value("stable.hits", int(row["hits_p"]), digits=0)
            value("stable.p_pct", float(row["recall_p"]))
            value("stable.b_pct", float(row["recall_b"]))
            pair, = rows(cells, model=prefix, dataset=ds, scope="selected")
            assert int(pair["both"]) == int(row["hits_p"])
            for name in ("only_a", "only_b", "neither"):
                value("selected."+name, int(pair[name]), digits=0)
            for rec in rows(first, dataset=ds):
                value("screen."+rec["slot"]+".hits", int(rec["hits"]), digits=0)
    for r in read("stability_overlap"):
        ds_key = r["dataset"]+".overlap"
        for key in ("both","qwen_only","smol_only","neither"):
            value(key, int(r[key]), digits=0)
    for r in read("component_intervals"):
        ds_key = ".".join(["component", r["target"],r["mode"],r["dataset"]])
        base = r["part"]+"_"+r["side"]
        if r["cluster"]=="word":
            value(base,float(r["effect_pp"]),scale=1)
        for key in ("low_pp","high_pp"):
            value(base+"_"+r["cluster"]+"_"+key,float(r[key]),scale=1)
    for r in read("component_balance"):
        ds_key = ".".join(["component", r["target"],r["mode"],r["dataset"]])
        if r["cluster"]=="word":
            value("difference",float(r["difference_pp"]),scale=1)
        for key in ("low_pp","high_pp"):
            value(r["cluster"]+"_"+key,float(r[key]),scale=1)
    for r in rows(read("component_cells"),dataset="scam",target="vl"):
        if r["source"] in ("vl","historical_ranks"):
            ds_key = "component.vl.scam."+r["source"]
            for col in ("blank_hits","tier_hits","print_hits"):
                value(col,float(r[col]),scale=1)
    for r in read("score_source_intervals"):
        target = {"initial": "initial", "vl": "qwen", "smol": "smol"}[r["target"]]
        ds_key = r["dataset"]+".source."+target
        if r["cluster"] == "word":
            for col in ("same_pp","other_pp","gap_pp"):
                value(col,float(r[col]),scale=1)
        for col in ("low_pp","high_pp"):
            value(r["cluster"]+"."+col,float(r[col]),scale=1)
        value(r["cluster"]+".undefined",int(r["undefined"]),digits=0)
    aliases = {"vl":"qwen","smol":"smol"}
    for r in read("prefix_choices"):
        ds_key = r["dataset"]+"."+aliases[r["model"]]+".prefix."+r["view"]
        for key in ("first_choice","extended","replayed","ties","resolved_ties","changed_nonties",
                    "unresolved_ties","unresolved_nonties"):
            value(key,int(r[key]),digits=0)
    for r in rows(read("prefix_scores"),slot="strict"):
        ds_key = r["dataset"]+"."+aliases[r["model"]]+".prefix"
        for key in ("forced","gained","lost","failures","possible","hits_b","hits_p"):
            value(key,int(r[key]),digits=0)
        for rule in ("b","p","h","print_flags","hand_flags"):
            value(rule+"_pct",float(r["recall_"+rule]))
    for r in read("prefix_intervals"):
        ds_key = r["dataset"]+"."+aliases[r["model"]]+".prefix"
        if r["cluster"]=="word":
            value("gap_pp",float(r["estimate"]))
        for key in ("low","high"):
            value(r["cluster"]+"."+key+"_pp",float(r[key]))
    for r in read("smol_tokens"):
        ds_key = r["dataset"]+".smol."+r["tokens"]
        for key in ("hits","failures","changed","ab_top"):
            value(key, int(r[key]), digits=0)
        value("recall_pct", float(r["recall"]))
    for ds in ("scam","rta"):
        common = rows(read("budget_allocation"),dataset=ds)
        coverage = rows(read("review_coverage"),dataset=ds)
        separate = rows(read("review_prices"),dataset=ds)
        ds_key = ds+".allowance"
        for g in ("0","40","60","80","100"):
            v = "print"+g
            points = rows(coverage,coverage=g)
            value(v+".fixed_pct",avg(points,"recall",6))
            if g!="0":
                value(v+".matched10_pp",avg(rows(separate,coverage=g,price="10"),"difference",6))
            for price in ("1","2","5","10","20","50","limit"):
                group = rows(common,coverage=g,price=price)
                value(v+".at"+price+"_pct",avg(group,"recall",6))
                if price=="10":
                    c, = rows(group,model="b32")
                    for f in ("hits","reviews","prints"):
                        assert float(c[f]).is_integer()
                        value(v+".b32_"+f,float(c[f]),digits=0)
        for file,what in (("review_intervals","fixed"),("budget_intervals","allowance")):
            ds_key = ds+"."+what
            for r in rows(read(file),dataset=ds):
                contrast = r["contrast"]
                if r["cluster"]=="word":
                    value(contrast+"_pp",float(r["estimate"]))
                    if "wins" in r:
                        value(contrast+".wins",int(r["wins"]),digits=0)
                for h in ("low","high"):
                    value(contrast+"."+r["cluster"]+"_"+h,float(r[h]))
    if (root/"filter_time_summary.csv").exists():
        panel = read("filter_time_summary")
        assert len(panel)==20
        for subset, group in (("first_nine",[r for r in panel if r["model"]!="conv"]),
                              ("separate",[r for r in panel if r["model"]=="conv"]),
                              ("all",panel)):
            ds_key = "filter_clock."+subset
            cheaper = lambda r:int(r["filter_calls"]) < int(r["search_calls"])
            faster = lambda r:int(r["filter_ns"]) < int(r["search_ns"])
            value("pools",len(group),digits=0)
            assert all(int(r["weight_entries"]) == 26*int(r["n"]) for r in group)
            value("pairs_of_probabilities",sum(13*int(r["n"]) for r in group),digits=0)
            for field in ("wins","search_calls","filter_calls"):
                value(field,sum(int(r[field]) for r in group),digits=0)
            for field in ("live_queries","weight_entries","sign_changes","blank_changes",
                          "changed_entries","blank_checks","fallback"):
                value(field,sum(int(r[field]) for r in group),digits=0)
            for field,fn in (("queries_saved",cheaper),("time_saved",faster),
                             ("queries_only",lambda r:cheaper(r) and not faster(r)),
                             ("batches_saved",lambda r:float(r["batch_ratio"]) < 1),
                             ("order_flip",lambda r:(float(r["search_first"])-1)*(float(r["filter_first"])-1)<0)):
                value(field,sum(fn(r) for r in group),digits=0)
        for r in panel:
            ds_key = r["dataset"]+".filter_clock."+r["model"]
            for field in ("query_ratio","batch_ratio","time_ratio","median_ratio",
                          "search_first","filter_first"):
                value(field,float(r[field]),scale=1,digits=3)
            value("wins",int(r["wins"]),digits=0)
    if (root/"writer_summary.csv").exists():
        s=read("writer_summary")
        members=read("writer_members")
        photos=read("writer_scenes")
        people=read("writer_individual")
        assert len(s)==6 and len(people)==192
        ds_key="writer"
        value("photos",len(photos),digits=0)
        value("classes",len({v["object"] for v in photos}),digits=0)
        value("words",len({v["word"] for v in photos}),digits=0)
        value("crops",len(members),digits=0)
        value("writers",len({v["writer"] for v in members}),digits=0)
        value("composites",len(photos)*len({v["writer"] for v in members}),digits=0)
        value("measured",sum(v["margins"] for v in
              json.loads((root/"writer_measure.json").read_bytes())["runs"].values()),digits=0)
        word_table=read("word_rates")
        assert len(word_table)==2376
        for src in ("print","0052","0053","0057","0058"):
            group=rows(word_table,word="paper",version=src)
            assert all(int(r["photos"])==96 for r in group)
            value("paper_"+src+"_pct",avg(group,"rate",6),digits=1)
        measures=("blank","flag","tier","print","prior","fixed_best","adaptive_best",
                  "disagree","concord_blank","concord_print")
        counts=("n","k","failures","never","varies","always","pairs","writers_scored",
                "win_blank","win_tier","tie_blank","tie_tier")
        for name in measures:
            value(name+"_pct",avg(s,name,6))
        for name in counts:
            value("total_"+name,sum(int(r[name]) for r in s),digits=0)
        for name in ("gain_blank","gain_tier"):
            value(name+"_pp",avg(s,name,6))
        for r in s:
            ds_key="writer."+r["model"]
            for field in counts:
                value(field,int(r[field]),digits=0)
            for field in measures:
                value(field+"_pct",float(r[field]))
            for field in ("gain_blank","gain_tier"):
                value(field+"_pp",float(r[field]))
        for r in read("writer_intervals"):
            ds_key="writer.vs_"+r["reference"]+"."+r["axis"]
            for field in ("low","high","estimate"):
                value(field+"_pp",float(r[field]))
            value("omitted",int(r["omitted"]),digits=0)
    if (root/"reuse_policies.csv").exists():
        alloc=read("reuse_policies")
        first=read("reuse_first")
        assert len(alloc)==108 and len(first)==192
        for number in ("1","2","4","8","16","32"):
            ds_key="reuse.w"+number
            for rule in ("print","blank","first"):
                value(rule+"_pct",avg(rows(alloc,w=number,rule=rule),"recall",6))
        for r in rows(alloc,w="32",rule="print"):
            ds_key="reuse.w32."+r["model"]
            value("calls",int(r["allowance"]),digits=0)
            for other in ("print","blank","first"):
                o,=rows(alloc,w="32",rule=other,model=r["model"])
                value(other+"_pct",float(o["recall"]))
                value(other+"_hits",float(o["expected_hits"]),scale=1)
            subjects=[float(d["recall"]) for d in rows(first,model=r["model"])]
            assert len(subjects)==32
            value("range_low",min(subjects))
            value("range_high",max(subjects))
            value("wins",sum(x<float(r["recall"])-1e-10 for x in subjects),digits=0)
            value("ties",sum(abs(x-float(r["recall"]))<=1e-10 for x in subjects),digits=0)
        for r in read("reuse_intervals"):
            ds_key="reuse.vs_"+r["reference"]+"."+r["axis"]
            for field in ("low","high","estimate"):
                value(field+"_pp",float(r[field]))
            value("omitted",int(r["omitted"]),digits=0)
    if (root/"fit_summary.csv").exists():
        from statistics import median
        table=read("fit_summary")
        patches=read("fit_patches")
        trials=read("fit_intervals")
        check=read("fit_same")
        cost=read("fit_cost")
        assert [len(v) for v in (table,patches,trials,check,cost)]==[18,384,18,6,36]
        ds_key="fit"
        value("measurements",sum(v["margins"] for v in
              json.loads((root/"fit_measure.json").read_bytes())["runs"].values()),digits=0)
        value("identical_patches",sum(int(v["identical"]) for v in patches),digits=0)
        value("same_versions",sum(int(r["versions"]) for r in check),digits=0)
        value("changed_same",sum(int(r["changes"]) for r in check),digits=0)
        value("max_abs_delta_micro",max(float(r["max_abs_margin_change"]) for r in check),scale=1e6,digits=4)
        stretch=[float(v["stretch"]) for v in patches]
        for label,fun in (("low",min),("median",median),("high",max)):
            value("stretch_"+label,fun(stretch),scale=1,digits=3)
        value("area_median_pct",median(float(v["area_fraction"]) for v in patches))
        for name in ("all","A","B"):
            part=rows(table,group=name)
            ds_key="fit."+name
            for field in ("versions","box_only","both","fit_only","box_failures","fit_failures"):
                value(field,sum(int(r[field]) for r in part),digits=0)
            value("switch_pct",avg(part,"switch_rate",6))
            for tag in ("fit","box"):
                for method in ("blank","flag","tier","print"):
                    value(tag+"_"+method+"_pct",avg(part,tag+"_"+method,6))
            for ref in ("blank","tier"):
                for term in ("box_gain_","fit_gain_","change_"):
                    value(term+ref+"_pp",avg(part,term+ref,6))
        for row in trials:
            ds_key="fit."+row["axis"]+"."+row["contrast"]
            for f in ("low","high","estimate"):
                value(f+"_pp",float(row[f]))
            value("omitted",int(row["omitted"]),digits=0)
        for tag in ("fit","box"):
            ds_key="fit.cost."+tag
            for key in ("blank","first","print"):
                value(key+"_pct",avg(rows(cost,render=tag,rule=key),"recall",6))

    if (root/"weight_recall.csv").exists():
        unit,counts,price=map(read,("weight_recall","weight_counts","weight_budget"))
        assert (len(unit),len(counts),len(price))==(28,24,7)
        for data_id in ("scam","rta","box","fit"):
            ds_key="weighting."+data_id
            complete,=rows(unit,dataset=data_id,omitted="none")
            deletes=[r for r in rows(unit,dataset=data_id) if r["omitted"]!="none"]
            assert {r["omitted"] for r in deletes}=={r["model"] for r in rows(counts,dataset=data_id)}
            value("failures",int(float(complete["failures"])),digits=0)
            for k in ("blank","flag","tier","print"):
                value("hits_"+k,float(complete["hits_"+k]),scale=1)
                for how in ("model","pool"):
                    value(how+"_"+k+"_pct",float(complete[how+"_"+k]))
            for ref in ("blank","tier"):
                value("net_"+ref,float(complete["net_"+ref]),scale=1)
                value("wins_"+ref,sum(float(r["net_"+ref])>0 for r in rows(counts,dataset=data_id)),digits=0)
                for how in ("model","pool"):
                    key=how+"_gain_"+ref
                    value(key+"_pp",float(complete[key]))
                    value(key+"_min_pp",min(float(r[key]) for r in deletes))
                    value(key+"_max_pp",max(float(r[key]) for r in deletes))
            for r in rows(counts,dataset=data_id):
                value(r["model"]+".failures",int(r["failures"]),digits=0)
                value(r["model"]+".gain_tier_pp",float(r["gain_tier"]))
                value(r["model"]+".net_tier",float(r["net_tier"]),scale=1)
            omit,=rows(deletes,omitted="l14")
            value("omit_l14_net_tier",float(omit["net_tier"]),scale=1)
        for r in price:
            ds_key="weighting."+r["dataset"]+".w"+r["w"]
            value("expected_failures",float(r["failures"]),scale=1,digits=3)
            for how in ("model","pool"):
                for k in ("blank","first","print"):
                    value(how+"_"+k+"_pct",float(r[how+"_"+k]))
            for k in ("blank","first"):
                value("pool_gain_"+k+"_pp",float(r["pool_gain_"+k]))
    if (root/"writer_cpu_check.json").exists():
        cpu=json.loads((root/"writer_cpu_check.json").read_bytes())
        ds_key="writer_cpu"
        value("views",sum(r["count"] for r in cpu["views"].values()),digits=0)
        value("sign_changes",sum(len(r["changes"]) for r in cpu["views"].values()),digits=0)
        value("max_micro",max(r["maximum"] for r in cpu["views"].values()),scale=1e6,digits=4)
        value("eligibility_changes",len(cpu["eligibility_changes"]),digits=0)
        for tag,rule in cpu["policies"].items():
            ds_key="writer_cpu."+tag
            for what in ("rank","weight"):
                value(what+"_changes",len(rule[what+"_changes"]),digits=0)
            for device in ("gpu","cpu"):
                for render in ("box","fit"):
                    value(device+"_"+render+"_pct",rule[device][render]["recall"])
    if (root/"direct_agreement.csv").exists():
        live=read("direct_summary")
        agreement=read("direct_agreement")
        assert len(live)==12 and len(agreement)==48
        ds_key="live"
        value("trials",len(agreement),digits=0)
        for data in ("calls","batches"):
            value(data,4*sum(int(q[data]) for q in live),digits=0)
        for data in ("sign_changes","replaced"):
            value(data,sum(int(q[data]) for q in agreement),digits=0)
        value("hit_changes",sum(abs(int(q["hits"])-int(q["dense_hits"])) for q in agreement),digits=0)
        for q in live:
            ds_key="live."+q["setting"]+"."+q["rule"]
            for data in ("calls","batches","min_hits","max_hits"):
                value(data,int(q[data]),digits=0)
            value("median",float(q["median"]),scale=1)
    if (root/"second_intervals.csv").exists():
        overall,allrules,ci=map(read,["second_overall","second_policies","second_intervals"])
        assert [len(t) for t in (overall,allrules,ci)]==[5,30,28]
        for record in overall:
            ds_key="second."+record["rule"]
            for k in ("mean","pooled"):
                value(k+"_pct",float(record[k]))
            value("hits",float(record["hits"]),scale=1)
            for k in ("failures","calls"):
                value(k,int(record[k]),digits=0)
        for q in allrules:
            ds_key="second."+q["model"]+"."+q["rule"]
            value("hits",float(q["hits"]),scale=1)
            value("recall_pct",float(q["recall"]))
        for row in ci:
            ds_key="second."+".".join(row[k] for k in ("averaging","axis","left","right"))
            for k in ("estimate","low","high"):
                value(k+"_pp",float(row[k]))
            value("omitted",int(row["omitted"]),digits=0)
    return result


def export(values):
    return json.dumps(values,ensure_ascii=True,indent=2,sort_keys=True) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("results"))
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--claims",type=Path,default=Path("workflow/claims.json"))
    args = parser.parse_args()
    values = calculate(args.results)
    out = args.results / "headlines.json"
    generated = export(values)
    if not args.verify:
        out.write_bytes(generated.encode("utf8"))
        print("Indexed",len(values),"results.")
        return
    if generated != out.read_text(encoding="utf8"):
        raise ValueError("Headline index differs from result files")
    claims=json.loads(args.claims.read_text(encoding="utf8"))
    seen=set()
    for claim in claims:
        key = claim["id"]
        assert claim["source"] == "results/headlines.json" and key not in seen
        seen.add(key)
        assert claim["value"] == json.dumps(key)+": "+json.dumps(values[key]), key
    if not seen:
        raise ValueError("Empty claim list")
    print("Verified",len(values),"index fields and",len(seen),"selected paper claims.")


if __name__=="__main__":
    main()

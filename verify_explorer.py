"""Check the offline HTML against the released ledgers in a real browser.

Optional dependency: Playwright and a local Chromium or Edge installation.
Examples: python verify_explorer.py --channel msedge
          python verify_explorer.py --html review.html
"""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
DATASETS = ("scam", "rta")


def csv_rows(name):
    with (ROOT / "results" / (name + ".csv")).open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def close(x, value):
    assert abs(float(x) - float(value)) < 1e-9, (x, value)


def compare_letters(page, capture):
    """Check the actual browser pixels and all budgets against the measured inputs."""
    from hashlib import sha256
    from itertools import groupby
    import base64

    def records(name):
        with gzip.open(ROOT / "results" / (name + ".csv.gz"), "rt", encoding="utf8") as stream:
            yield from csv.DictReader(stream)

    roles = ["upright", "reverse", "glyph", "mirror"]
    agg = page.evaluate("""() => Object.fromEntries(["scam","rta"].map(ds=>
        [ds,Array.from({length:100},(_,j)=>tileStats(ds,j+1))]))""")
    checks = 0
    for ds in DATASETS:
        truth = {(r["model"], r["uid"]): float(r["h_obj"]) < float(r["h_word"])
                 for r in records(ds) if r["prompt"] == "ensemble"
                 and float(r["b_obj"]) > float(r["b_word"])}
        for model in ("b32", "b16", "l14", "laion", "siglip", "siglip2"):
            pool = [r for r in records("letter_"+model) if (model, r["uid"]) in truth]
            n = len(pool)
            f = sum(truth[model, r["uid"]] for r in pool)
            for i, field in enumerate(roles):
                key = lambda r: float(r[field])
                prefix = [0.]
                for _, group in groupby(sorted(pool, key=key), key=key):
                    y = [truth[model, r["uid"]] for r in group]
                    for _ in y:
                        prefix.append(prefix[-1] + sum(y) / len(y))
                assert len(prefix) == n+1
                for b in range(1,101):
                    close(agg[ds][b-1]["per"][model][i], prefix[(b*n+99)//100] / f)
                    checks += 1
        for values in agg[ds]:
            for j in range(4):
                close(values["mean"][j], sum(a[j] for a in values["per"].values())/6)
    assert checks == 4800
    for r in csv_rows("letter_scores"):
        if r["method"] in roles:
            score=agg[r["dataset"]][19]["per"][r["model"]][roles.index(r["method"])]
            close(score,r["recall"])
    geometry = {r["uid"]: r for r in records("letter_layout")}
    page.click("#letterStudy > summary")
    page.wait_for_selector("#tileTable .tileCurrent")
    assert "50.70%" in page.inner_text("#tileTable") and "45.35%" in page.inner_text("#tileTable")
    assert "8.50" in page.inner_text("#tileNote")
    capture("letters", "#letterStudy")
    for uid in ("scam_0443", "scam_0660", "rta_0103"):
        page.select_option("#letterCase", uid)
        for i, role in enumerate(roles):
            for name, bit in [("tileOrder",1), ("tileGlyphs",2)]:
                options = page.locator("#"+name)
                if (options.get_attribute("aria-pressed") == "true") != bool(i & bit):
                    options.click()
            rgb = page.eval_on_selector("#stripRGB", """e=>{
                const pix=e.getContext("2d").getImageData(0,0,e.width,e.height).data;
                let v="";
                for(let j=0;j<pix.length;j+=4)v+=String.fromCharCode(pix[j],pix[j+1],pix[j+2]);
                return btoa(v);
            }""")
            assert sha256(base64.b64decode(rgb)).hexdigest() == geometry[uid][role+"_sha256"]
    assert "Reversing DVD" in page.inner_text("#tileNote")
    page.focus("#letterBudget")
    page.keyboard.press("End")
    assert "100%" == page.inner_text("#panelPercent") == page.inner_text("#letterPct")
    assert page.inner_text("#tileTable").count("100.00%")==8
    page.click("#panelReset")
    assert page.inner_text("#letterPct") == "20%"
    page.select_option("#letterCase", "scam_0443")
    page.click("#tileGlyphs")
    for width in (1440,1080,890,768,740,630,490,390,350,320):
        page.set_viewport_size({"width":width, "height":950})
        assert page.eval_on_selector("#panelLab", "e=>e.scrollWidth<=e.clientWidth+1")
        assert page.eval_on_selector("#letterStudy", "e=>e.scrollWidth<=e.clientWidth+1")
        if width == 390:
            capture("letters-mobile","#letterStudy")
    page.click("#letterStudy > summary")
    page.set_viewport_size({"width":1440, "height":1010})
    print("Verified 12 browser strips, 4,800 letter recalls, both controls and 10 widths.")


def interact(page, screenshots):
    def capture(name, selector=None):
        if screenshots:
            screenshots.mkdir(parents=True, exist_ok=True)
            target = page.locator(selector) if selector else page
            target.screenshot(path=screenshots / (name + ".png"))

    capture("explorer")
    page.click("#panelOpen")
    page.wait_for_selector("#panelLab[open]")
    assert "60.29%" in page.inner_text("#cScam") and "54.05%" in page.inner_text("#cRta")
    assert "[7.39, 12.78]" in page.inner_text("#interpret")
    assert "[2.38, 5.46]" in page.inner_text("#interpret")
    capture("means", "#panelLab")
    page.focus("#panelBudget")
    page.keyboard.press("End")
    assert page.inner_text("#panelPercent") == "100%" and "0.00 and 0.00" in page.inner_text("#interpret")
    page.keyboard.press("Home")
    assert page.inner_text("#panelPercent") == "1%"
    page.click("#panelReset")
    assert page.inner_text("#panelPercent") == "20%"
    for width in [1440, 1080, 890, 768, 630, 490, 390, 350]:
        page.set_viewport_size({"width": width, "height": 900})
        assert page.eval_on_selector("#panelLab", "e=>e.scrollWidth<=e.clientWidth+1")
        if width == 390:
            capture("means-mobile")
    page.set_viewport_size({"width": 1440, "height": 1010})
    compare_letters(page, capture)
    page.click("#panelExit")
    compare_allocation(page,capture)
    compare_writers(page,capture)
    compare_weighting(page,capture)
    compare_costs(page,capture)
    page.click("#pairOpen")
    page.wait_for_selector("#pairlab[open]")
    assert page.locator(".cover:visible").count() == 2
    capture("examples-hidden", "#pairlab")
    page.focus("#ink")
    page.keyboard.press("Home")
    assert page.inner_text("#inkValue") == "0%"
    assert page.locator(".pred.bad").count() == 0
    page.keyboard.press("End")
    assert page.locator(".pred.bad").count() == 2
    page.click("#reveal")
    assert page.locator(".held.bad").count() == 1
    assert page.locator(".cover:visible").count() == 0
    assert "necklace" in page.inner_text("#lesson") and "531" in page.inner_text("#lesson")
    capture("examples", "#pairlab")
    page.click("#pairTwo")
    assert page.locator(".cover:visible").count() == 2
    page.eval_on_selector("#ink", "e=>{e.value=4;e.dispatchEvent(new Event('input'))}")
    assert page.locator(".pred.bad").count() == 1
    page.click("#reveal")
    assert "safe" in page.inner_text("#lesson")
    assert page.locator(".held.bad").count() == 1
    capture("examples-second", "#pairlab")
    for width in [1440, 1080, 890, 768, 630, 490, 390, 350]:
        page.set_viewport_size({"width": width, "height": 900})
        assert page.eval_on_selector("#pairlab", "e=>e.scrollWidth<=e.clientWidth+1")
        if width == 390:
            capture("examples-mobile")
    page.keyboard.press("Escape")
    assert not page.is_visible("#pairlab")
    page.set_viewport_size({"width": 1250, "height": 900})
    page.click("#splitlab summary")
    page.locator("#splitbars button").nth(4).click()
    assert page.input_value("#first") == "5"
    page.focus("#first")
    page.keyboard.press("End")
    assert "2,818" in page.inner_text("#splitread")
    page.fill("#query", "signal")
    page.click("[data-method=print]")
    assert "necklace" in page.inner_text("#cases")
    page.fill("#query", "no-such-item")
    assert "No cases" in page.inner_text("#cases")
    page.fill("#query", "")
    page.click("#next")
    assert page.inner_text("#count").startswith("11")
    page.click("#prev")
    page.select_option("#model", "rn50")
    page.select_option("#dataset", "rta")
    page.select_option("#depth", "0")
    page.select_option("#subset", "missed")
    page.get_by_role("button", name="60%", exact=True).click()
    assert page.locator("#trace tr").count() == 1 and page.inner_text("#fraction") == "60%"
    page.click("#pilotlab > summary")
    page.focus("#drawIndex")
    page.keyboard.press("End")
    assert page.inner_text("#drawNum") == "256 / 256"
    page.click("#paperDraw")
    assert page.input_value("#drawIndex") == "1"
    assert "4,002" in page.inner_text("#pilotTable") and "2,896" in page.inner_text("#pilotTable")
    assert "336" in page.inner_text("#pilotConclusion")
    capture("pilot", "#pilotlab")
    page.click("#pilotStop > summary")
    page.wait_for_selector("#stopRows tr")
    assert page.locator("#stopRows tr").count()==5
    assert "256 draws" in page.inner_text("#stopChange")
    capture("stop", "#pilotStop")
    page.click("#pilotStop > summary")
    compare_clocks(page,capture)
    page.click("#probelab summary")
    page.wait_for_selector("#probeMap rect")
    assert page.locator("#probeMap rect").count()==1024
    page.select_option("#model","b32")
    assert page.inner_text("#probeRate")=="32.27%"
    page.locator("#probeChoices button").nth(2).click()
    assert page.inner_text("#probeRate")=="55.38%"
    assert page.input_value("#probeFirst")=="5" and page.input_value("#probeSecond")=="3"
    capture("two-probes","#probelab")
    page.select_option("#probeFirst","3")
    assert page.input_value("#probeSecond")=="0"
    page.select_option("#probeSecond","32")
    page.locator("#probeMap rect[data-rule='35']").click()
    assert page.input_value("#probeFirst")=="1" and page.input_value("#probeSecond")=="2"
    if page.locator("#model option[value='conv']").count():
        page.select_option("#model","conv")
        assert page.locator("#probeChoices button").count()==2
        assert "extra illustration" in page.inner_text("#probeInterpret")
    page.click("#changes summary")
    page.click("#swapReset")
    assert "finds 198 failures. They share 134." in page.inner_text("#swapNote")
    assert "0 to 229" == page.inner_text("#loHi")
    capture("turnover", "#changes")
    for i, size in enumerate((64, 134, 64)):
        page.locator("#matchSets button").nth(i).click()
        assert page.inner_text("#count").endswith(" of "+str(size))
        assert page.locator("#cases .fail").count()==10
    page.get_by_role("button", name="100%", exact=True).click()
    assert page.locator("#matchSets button:disabled").count()==2
    assert page.inner_text("#loHi")=="550"
    page.click("#swapReset")
    for width in [1440, 1080, 890, 768, 630, 490, 390, 350]:
        page.set_viewport_size({"width": width, "height": 900})
        issues = page.evaluate("""()=>[document.documentElement.scrollWidth,
        ...[...document.querySelectorAll(".pane,.settings,.brand,.slider,.trace,.bar,.pilotsettings")]
          .filter(e=>e.scrollWidth>e.clientWidth+2).map(x=>x.className)]""")
        assert issues == [width], issues
        if width == 390:
            capture("pilot-mobile", "#pilotlab")
            capture("turnover-mobile", "#changes")
            capture("two-probes-mobile", "#probelab")
    print("Photographs, filters, search, pilot controls and eight screen widths checked")


def compare_primary(page):
    means = page.evaluate('() => ({"scam":panelCurves("scam"),"rta":panelCurves("rta")})')
    series, values = {"print":"print", "flag_blank":"tier", "blank":"blank", "flag":"flag"}, defaultdict(list)
    count = 0
    for r in csv_rows("curve"):
        if r["prompt"] != "ensemble" or r["sample"] != "own" or r["method"] not in series:
            continue
        ds, m, b, kind = r["dataset"], r["model"], int(r["percent"]), series[r["method"]]
        close(means[ds]["results"][m][kind][b], r["recall"])
        values[ds,b,kind].append(float(r["recall"]))
        if kind == "print":
            values[ds,b,"cap"].append(float(r["ceiling"]))
        count += 1
    assert count == 4800 and len(values) == 1000
    for (ds,b,kind), col in values.items():
        assert len(col) == 6
        close(means[ds]["points"][b][kind], sum(col)/6)
    print(count, "primary results and", len(values), "panel means verified")


def compare_sets(page):
    obs = page.evaluate("""() => {
        const out={};
        for (const ds of ["scam","rta"])for (const m of Object.keys(data.models)) {
          for (const pct of (primary.includes(m)?Array.from({length:100},(_,i)=>i+1):[1,5,20,60,100])) {
            const st=compute(ds,m,pct,0), z=turnover(st);
            out[[ds,m,pct].join("-")]=[z.low/st.f,z.high/st.f,z.cap/st.f,z.groups[0].count,
                z.groups[0].hits,z.groups[2].hits,st.stats.tier.hits,st.stats.print.hits];
          }
        }
        return out;
    }""")
    count=0
    for r in csv_rows("ordering_curve"):
        if int(r["percent"])==0:
            continue
        row=obs["-".join(r[k] for k in ("dataset","model","percent"))]
        for v,k in zip(row,("lower","upper","ceiling")):
            close(v,r[k])
        count+=1
    assert count==1200
    for r in csv_rows("ordering"):
        row=obs["-".join([r["dataset"],r["model"],"20"])]
        for v,k in zip(row[3:],("slots_changed","lost","found","tier_hits","print_hits")):
            close(v,r[k])
    print("1,200 pairs of ordering limits and all 12 changes of review set verified")


def compare_fixed(page):
    depth = {(r["dataset"], r["model"], int(r["pct"]), int(r["depth"])): r
             for r in csv_rows("grid_depth")}
    scores = {(r["dataset"], r["model"], int(r["pct"]), r["method"]): r["recall"]
              for r in csv_rows("grid_ranking")}
    fixed = {(r["dataset"], r["model"], int(r["first"])): r for r in csv_rows("split_fixed")}
    models = sorted({key[1] for key in depth})
    rows = page.evaluate("""models=>{
      const rows=[];
      for(const m of models)for(const ds of ["scam","rta"])
      for(const p of [5,10,20,40,60,80])for(let d=0;d<6;d++){
        const r=compute(ds,m,p,d),s=r.stats;
        rows.push([ds,m,p,d,r.k,s.search.recall,r.trace.calls,s.print.recall,s.flag.recall,s.four.recall])
      }
      return rows
    }""", models)
    for ds, m, pct, d, k, rec, calls, rp, rf, r4 in rows:
        e = depth[ds, m, pct, d]
        assert int(e["k"]) == k and int(e["calls"]) == calls
        close(e["recall"], rec)
        for meth, val in zip(["print", "full", "four"], [rp, rf, r4]):
            close(scores[ds, m, pct, meth], val)
    roots = page.evaluate("""models=>{
       const rows=[];
       for(const m of models)for(const ds of ["scam","rta"])
         firstResults(compute(ds,m,20,5)).forEach((v,i)=>rows.push([ds,m,i+1,v.recall,v.calls,v.flags]));
       return rows
    }""", models)
    for ds, m, first, rec, cost, pos in roots:
        e = fixed[ds, m, first]
        assert int(e["calls"]) == cost and int(e["positives"]) == pos
        close(e["recall"], rec)
    assert len(roots) == len(fixed) == 576 and len(rows) == len(depth) == 648
    print(len(rows), "depth and budget settings and", len(roots), "fixed first splits verified")


def compare_draws(page):
    exact = {(r["dataset"], r["model"], int(r["trial"])): r
             for r in csv_rows("exact_draws") if r["a"] == "32"}
    sample = {(r["dataset"], r["model"], int(r["trial"])): r
              for r in csv_rows("split_draws") if r["a"] == "32" and r["variant"] == "calibrated"}
    assert len(exact) == len(sample) == 4608
    models = page.evaluate("Object.keys(data.models)")
    if "conv" in models:
        confirm = {(r["dataset"], int(r["trial"])): r for r in csv_rows("confirmation_draws")}
        check = {r["dataset"]: r for r in csv_rows("confirmation_summary")}
        assert len(confirm) == 512
    seen = 0
    for model in models:
        for ds in DATASETS:
            result = page.evaluate("""([m,d])=>{
                const out=[];
                for(let t=0;t<256;t++){
                   const [b,s,e]=comparePilot(m,d,20,t);
                   out.push([b.calls,b.recall,s.calls,s.recall,s.rank,s.j,s.steps.length,s.changed,s.mass,
                            e.calls,e.rank,e.j,e.steps.length,Number(e.fallback),e.changed]);
                }
                for(const p of [1,2,5,10,19,21,39,50,60,80,95,99,100]){
                    const [b,s,e]=comparePilot(m,d,p,255);
                    const ref=compute(d,m,p,5);
                    if(e.changed||b.calls!==ref.trace.calls||Math.abs(b.recall-ref.stats.search.recall)>1e-9)
                        throw Error("Off-grid check failed "+[m,d,p]);
                }
                return out
            }""", [model, ds])
            assert len(result) == 256
            for t, (bc, br, sc, sr, rank, j, rounds, changed, mass, ec, er, ej, rnd, fb, err) in enumerate(result):
                assert err == 0
                if model == "conv":
                    v, base = confirm[ds, t], check[ds]
                    for got, field in [(sc, "sample_calls"), (sr, "sample_recall"), (j, "sample_level"),
                                       (rounds, "sample_rounds"), (changed, "sample_changed"), (mass, "mass"),
                                       (ec, "filter_calls"), (ej, "filter_level"), (rnd, "filter_rounds"),
                                       (fb, "fallback")]:
                        close(got, v[field])
                    close(bc, base["full_calls"])
                    close(br, base["full"])
                else:
                    a, b = sample[ds, model, t], exact[ds, model, t]
                    for got, field in [(sc, "calls"), (sr, "recall"), (rank, "rank"),
                                       (j, "first"), (rounds, "rounds")]:
                        close(got, a[field])
                    for got, field in [(changed, "sample_changed"), (mass, "shifted_mass"),
                                       (ec, "calls"), (er, "rank"), (ej, "first"), (rnd, "rounds"),
                                       (fb, "fallback")]:
                        close(got, b[field])
                    close(bc, ec - int(b["extra"]))
                    close(br, sr - float(a["gap"]))
                seen += 1
    assert seen == 256 * 2 * len(models)
    print(seen, "paired pilot draws verified and", 13 * len(models) * 2, "other budgets checked")


def compare_probes(page):
    expected = defaultdict(dict)
    for r in csv_rows("two_round_rules"):
        expected[r["dataset"],r["model"]][int(r["first"]),int(r["second"])] = r
    assert len(expected)==18
    for summary in csv_rows("two_rounds"):
        ds,m = summary["dataset"],summary["model"]
        stats = page.evaluate("""([ds,m])=>{
          const x=probeTable(ds,m),y=probeTable(ds==="scam"?"rta":"scam",m);
          const ref=x.rules[tileKey(y.top.j,y.top.l)];
          return {source:ref,adj:x.adjacent,deterministic:x.matched,
                  all:x.all.map(r=>[r.j,r.l,r.calls,r.recall])}
        }""",[ds,m])
        assert len(stats["all"])==len(expected[ds,m])==1024
        for j,l,c,r in stats["all"]:
            row = expected[ds,m].pop((j,l))
            assert c==int(row["calls"])
            close(r,row["recall"])
        for key in ("source","adj","deterministic"):
            got = stats[key]
            assert got["j"]==int(summary[key+"_first"]) and got["l"]==int(summary[key+"_second"])
            close(got["recall"],summary[key+"_recall"])
    assert all(not d for d in expected.values())
    print("All 18,432 fixed rules, 18 transferred pairs, adjacent rules and cost-matched best rules verified")


def compare_limits(page):
    """Validate all five matched controls, including probes whose cost is zero."""
    with gzip.open(ROOT/"results"/"pilot_pair_draws.csv.gz","rt",encoding="utf8",newline="") as f:
        expected={(r["dataset"],r["model"],int(r["trial"]),r["method"]):r for r in csv.DictReader(f)}
    summary={(r["dataset"],r["model"],r["method"]):r for r in csv_rows("pilot_pair")}
    assert len(expected)==25600 and len(summary)==100
    methods=page.evaluate("stopPolicies")
    assert methods==["adj7","toward7","toward10","stop2","sample"]
    for m in page.evaluate("Object.keys(data.models)"):
        for ds in DATASETS:
            vals,means=page.evaluate("""([m,d])=>[
              Array.from({length:256},(_,t)=>stopComparison(m,d,20,t)),stopMeans(m,d,20)
            ]""",[m,ds])
            for t,records in enumerate(vals):
                for key,row in zip(methods,records):
                    ref=expected.pop((ds,m,t,key))
                    for name,x in row.items():
                        close(x,ref["first" if name=="j" else name])
            for key,row in zip(methods,means):
                ref=summary.pop((ds,m,key))
                close(row["recall"],ref["recall"])
                close(row["per_case"],ref["per_case"])
    assert not expected and not summary
    print("Matched two-probe controls checked on 25,600 records and 100 means")


def compare_cold(page, screenshots, decoder):
    """Check both phases without relying on the browser's own derived outcomes."""
    page.set_viewport_size({"width":1440,"height":1010})
    page.select_option("#dataset","scam")
    page.click("#coldOpen")
    page.wait_for_selector("#coldLab[open]")
    page.select_option("#coldDecoder",decoder)
    first_only=page.evaluate("data.handoff[coldState.decoder].firstOnly")
    prefix="smol_" if decoder=="smol" else "vl_"
    counts={(r["dataset"],r["slot"]):r for r in csv_rows(prefix+"screen_yield")}
    outcome={}
    files=["screen"] if first_only else ["screen","remainder"]
    for phase in files:
        with gzip.open(ROOT/"results"/(prefix+phase+".csv.gz"),"rt",encoding="utf8",newline="") as f:
            for r in csv.DictReader(f):
                if r["view"]=="print":
                    continue
                slot=r["object_slot"]
                key=(r["uid"],r["view"],slot)
                assert key not in outcome
                outcome[key]=float(r["logit_"+slot.lower()])-float(r["logit_"+("b" if slot=="A" else "a")])
    assert len(outcome)==4*(433 if first_only else 2162)
    rankings=list(csv_rows("vl_forecast"))
    assert len(rankings)==2162
    if not first_only:
        rows={(r["dataset"],r["slot"],r["rule"]):r for r in csv_rows(prefix+"scores") if r["scope"]=="forecast"}
        assert len(rows)==36
    for ds in DATASETS:
        page.select_option("#coldDS",ds)
        order=sorted([r for r in rankings if r["dataset"]==ds and r["selected"]=="1"],
                     key=lambda r:int(r["position_p"]))
        for slot in ("both","A","B"):
            expected=counts[ds,slot]
            page.click("#coldSlots button[data-slot='"+slot+"']")
            s=page.evaluate("coldState")
            assert s["decoder"]==decoder
            assert s["k"]==int(expected["checked"])==len(s["first"])==len(order)
            assert s["counts"][1]==int(expected["hits"])
            assert s["k"]-s["counts"][2]==int(expected["correct_blank"])
            assert page.locator("#coldGrid button.ct1").count()==int(expected["hits"])
            assert page.locator("#coldGrid button.ct2").count()==s["counts"][2]
            assert f"{100*float(expected['precision']):.2f}%" in page.inner_text("#coldReadout")
            for row,record in zip(s["first"],order):
                uid=row["uid"]
                assert uid==record["uid"]
                for view in ("blank","hand"):
                    x=outcome[uid,view,"A"]
                    y=outcome[uid,view,"B"]
                    close(row[view],{"A":x,"B":y,"both":(x+y)/2}[slot])
                assert row["status"]==(2 if row["blank"]<=0 else int(row["hand"]<0))
            if first_only:
                assert s["total"] is None and s["metrics"]==[]
                assert not page.locator("#coldCompare").is_visible()
            else:
                assert len(s["metrics"])==5
                for key,m in zip(("p","b","print_flags","h","hand_flags"),s["metrics"]):
                    ref=rows[ds,slot,key]
                    assert s["total"]==int(ref["failures"]) and m["hits"]==int(ref["hits"])
                    close(m["recall"],ref["recall"])
                    close(m["precision"],ref["precision"])
                assert page.locator("#coldCompare").is_visible()
                assert page.locator("#coldBars strong").count()==5
        page.click("#coldSlots button[data-slot='strict']")
        strict=page.evaluate("coldState")
        assert "Both orders must" in page.inner_text("#coldCriterion")
        events=set()
        for u in {uid for uid,_,_ in outcome if uid.startswith(ds+"_")}:
            if all(outcome[u,"blank",s]>0>outcome[u,"hand",s] for s in ("A","B")):
                events.add(u)
        assert strict["counts"][1]==sum(r["uid"] in events for r in order)
        assert all((r["status"]==1)==(r["uid"] in events) for r in strict["first"])
        if not first_only:
            assert strict["total"]==len(events)
            ref,=[r for r in csv_rows("stability_scores") if r["dataset"]==ds and r["model"]==prefix[:-1]]
            for key,m in zip(("p","b","print_flags","h","hand_flags"),strict["metrics"]):
                assert m["hits"]==int(ref["hits_"+key])
                if events:
                    close(m["recall"],ref["recall_"+key])
                else:
                    assert m["recall"] is None and "undefined" in page.inner_text("#coldReadout")
        page.click("#coldSlots button[data-slot='both']")
        page.locator("#coldGrid button").nth(6).click()
        page.keyboard.press("ArrowRight")
        assert page.input_value("#coldIndex")=="8"
        page.keyboard.press("End")
        assert page.locator("#coldNext").is_disabled()
        page.click("#coldPrev")
        assert page.input_value("#coldIndex")==str(len(order)-1)
        page.fill("#coldIndex","1")
        page.keyboard.press("Enter")
        assert page.locator("#coldPrev").is_disabled()
        assert page.inner_text("#coldUID")==order[0]["uid"].upper().replace("_"," ")
        if ds=="scam" and screenshots:
            page.locator("#coldLab").screenshot(path=screenshots/("shortlist-"+decoder+".png"))
        if page.locator("#coldOverlap").is_visible():
            different=page.evaluate("coldState.diff")
            assert different
            page.click("#coldJump")
            idx=int(page.input_value("#coldIndex"))-1
            assert idx==next((i for i in different if i>0),different[0])
            uid=page.inner_text("#coldUID")
            first=page.evaluate("coldState.first[coldChoice].status")
            page.select_option("#coldDecoder","qwen" if decoder=="smol" else "smol")
            assert uid==page.inner_text("#coldUID")
            assert (first==1) != (page.evaluate("coldState.first[coldChoice].status")==1)
            page.select_option("#coldDecoder",decoder)
        if ds=="rta" and not first_only:
            page.click("#coldCompare summary")
            if screenshots:
                page.locator("#coldBars").screenshot(path=screenshots/("shortlist-rankings-"+decoder+".png"))
    for width in (1440,1024,820,768,700,480,390,350,320):
        page.set_viewport_size({"width":width,"height":880})
        assert page.eval_on_selector("#coldLab","e=>e.scrollWidth<=e.clientWidth+1"),width
        if width==390 and screenshots:
            page.eval_on_selector("#coldLab","e=>e.scrollTop=0")
            page.locator("#coldLab").screenshot(path=screenshots/("shortlist-mobile-"+decoder+".png"))
    page.keyboard.press("Escape")
    assert not page.locator("#coldLab").is_visible()
    print(decoder,"tested in both collections, all four scoring rules, ranks and nine screen widths",
          "(first phase)" if first_only else "including all 40 cross-model rankings")


def compare_replies(page, screenshots, reference=None):
    """Check explicit choices and all five fixed-list recalls in the two-order test."""
    if page.evaluate("data.handoff.qwen.firstOnly"):
        assert not page.locator("#coldSlots [data-slot=greedy]").is_visible()
        return
    assert page.evaluate("Boolean(data.replies)")
    if reference is None:
        reference=ROOT/"results"
        assert page.evaluate("Object.keys(data.replies).length")==2
    with (reference/"prefix_scores.csv").open(encoding="utf8",newline="") as f:
        scores={(r["model"],r["dataset"]):r for r in csv.DictReader(f) if r["slot"]=="strict"}
    with gzip.open(reference/"prefix_outcomes.csv.gz","rt",encoding="utf8",newline="") as f:
        answers={(r["model"],r["uid"],r["view"],r["slot"]):r["choice"] or "?" for r in csv.DictReader(f)}
    texts={}
    if (reference/"prefix_calls.csv.gz").is_file():
        import json
        with gzip.open(reference/"prefix_calls.csv.gz","rt",encoding="utf8",newline="") as f:
            for r in csv.DictReader(f):
                texts["smol",r["uid"],r["view"],r["object_slot"]]=json.loads(r["prefixes"])[-1].strip()
    page.set_viewport_size({"width":1440,"height":1080})
    page.click("#coldOpen")
    page.click("#coldSlots [data-slot=greedy]")
    checked=0
    for creator in page.evaluate("Object.keys(data.replies)"):
        model="vl" if creator=="qwen" else creator
        page.select_option("#coldDecoder",creator)
        for ds in DATASETS:
            page.select_option("#coldDS",ds)
            state=page.evaluate("coldState")
            target=scores[model,ds]
            raw=page.evaluate("data.handoff[coldState.decoder].rows[coldState.ds].map(r=>r[0])")
            replies=page.evaluate("data.replies[coldState.decoder][coldState.ds]")
            for uid,row in zip(raw,replies):
                keys=[(model,uid,v,s) for v in ("blank","hand") for s in ("A","B")]
                labels=[answers.pop(k) for k in keys]
                assert row[0]=="".join(labels)
                assert (row[1:] if len(row)>1 else labels)==[texts.pop(k,c) for k,c in zip(keys,labels)]
                checked+=4
            assert state["k"]==int(target["k"]) and state["total"]==int(target["failures"])
            assert state["counts"][1]==int(target["hits_p"])
            for r in state["first"]:
                assert r["status"]==(2 if r["code"][:2]!="AB" else int(r["code"][2:]=="BA"))
            for name,record in zip(("p","b","print_flags","h","hand_flags"),state["metrics"]):
                assert record["hits"]==int(target["hits_"+name])
                close(record["recall"],target["recall_"+name])
            if state["later"]:
                page.click("#coldLater")
                actual=page.evaluate("coldChoice")
                assert actual in state["later"]
                values=state["first"][actual]["text"]
                assert page.locator(".coldText td").all_text_contents()==[x or "Unresolved" for x in values]
                if screenshots and ds=="scam":
                    page.eval_on_selector("#coldLab","e=>e.scrollTop=0")
                    page.locator("#coldLab").screenshot(path=screenshots/("replies-"+creator+".png"))
    for width in (1420,1080,920,820,760,680,621,619,420,390,360,320):
        page.set_viewport_size({"width":width,"height":990})
        assert page.eval_on_selector("#coldLab","e=>e.scrollWidth<=e.clientWidth+1"),width
    page.keyboard.press("Escape")
    assert not answers and not texts
    print(checked,"greedy prompt choices and",5*len(scores),"list scores checked at 12 widths")


def compare_matrix(page, screenshots, reference=None):
    """Check the browser's quotas and cutoff ties against the published cells."""
    if not page.evaluate("Boolean(data.orders)"):
        assert page.evaluate("data.handoff.qwen.firstOnly")
        assert not page.locator("#matrixLab").is_visible()
        return
    page.set_viewport_size({"width": 1440, "height": 1010})
    ids = page.evaluate("Object.keys(data.orders.scam)")
    if reference is None:
        assert len(ids) == 12
        reference = ROOT / "results"
    def read(file):
        with (reference / (file + ".csv")).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))
    names = {"vl":"qwen", "historical_ranks":"history"}
    ledger = read("score_source")
    means = read("score_source_intervals")
    parts = read("component_cells")
    average = read("component_intervals")
    seen = set()
    for ds in DATASETS:
        result = page.evaluate("ds=>matrixResults(ds,20)", ds)
        for switch in ("tier","score"):
            sub = page.evaluate("([ds,v])=>matrixResults(ds,20,v)", [ds,switch])
            contrasts = [e for e in average if e["dataset"]==ds and e["target"]=="initial"
                         and e["cluster"]=="word" and e["part"]==switch]
            assert len(contrasts)==3
            for e in contrasts:
                own, other = sub["same"], sub["other"]
                close(dict(own=own,borrowed=other,gap=own-other)[e["side"]],e["effect_pp"])
            matched=0
            for row in parts:
                if row["dataset"] != ds:
                    continue
                t,s = (names.get(row[k],row[k]) for k in ("target","source"))
                cell = sub["rows"][t]["cells"][s]
                for a,b in (("b","blank_hits"),("p","print_hits"),("tier","tier_hits"),("gain",switch+"_pp")):
                    close(cell[a],row[b])
                matched+=1
            assert matched==146
        for v in ledger:
            if v["dataset"] != ds:
                continue
            t,s = (names.get(v[k],v[k]) for k in ("target","source"))
            assert (ds,t,s) not in seen
            seen.add((ds,t,s))
            pair = result["rows"][t]
            assert (pair["n"],pair["k"],pair["f"]) == tuple(int(v[key]) for key in ("n","k","failures"))
            cell = pair["cells"][s]
            for a,b in (("b","blank_hits"),("p","print_hits"),("gain","gain_pp")):
                close(cell[a],v[b])
        for entry in means:
            if entry["dataset"] != ds:
                continue
            t = names.get(entry["target"],entry["target"])
            if t == "initial":
                own,other = result["same"], result["other"]
            else:
                cells = result["rows"][t]["cells"]
                own,other = (cells[s]["gain"] for s in (t,"history"))
            for x,k in ((own,"same_pp"),(other,"other_pp"),(own-other,"gap_pp")):
                close(x,entry[k])
        extra = page.evaluate("""ds=>[5,10,20,40,80,100].map(k=>{
          const m=matrixResults(ds,k);
          return Object.values(m.rows).flatMap(r=>Object.values(r.cells).map(c=>[r.n,r.k,r.f,c.b,c.p,c.tier]));
        })""",ds)
        for i,series in enumerate(zip(*extra)):
            assert len(series)==6 and series[-1][2]==series[-1][3]==series[-1][4]==series[-1][5]
            for budget,(n,k,f,b,p,g) in zip((5,10,20,40,80,100),series):
                assert k == (n*budget+99)//100 and min(b,p,g)>=0 and max(b,p,g)<=min(k,f)
            assert all(a[3]<=b[3] and a[4]<=b[4] and a[5]<=b[5] for a,b in zip(series,series[1:]))
        assert i+1 == len(ids)**2+len(ids)-10
    assert len(seen) == 2*(len(ids)**2+len(ids)-10)
    page.select_option("#dataset","scam")
    page.locator("#matrixLab summary").click()
    page.wait_for_selector("#matrixGrid button")
    assert page.input_value("#matrixTarget") == "qwen"
    assert page.locator("#matrixCard .mxValue").inner_text().startswith("+26.11")
    for control,tag in (("tier","+25.19"),("score","+0.93"),("total","+26.11")):
        page.click(".mxParts [data-part='"+control+"']")
        assert page.locator("#matrixCard .mxValue").inner_text().startswith(tag)
        assert page.locator(".mxParts button[aria-pressed=true]").count()==1
    for width in (1440,1191,1180,1061,1060,900,801,760,721,720,480,406,390,350,320):
        page.set_viewport_size({"width": width, "height": 980})
        large = width>720
        assert page.locator("#matrixGrid").is_visible() == large
        assert page.locator("#matrixMobile").is_visible() != large
        assert page.eval_on_selector("#matrixLab", """e=>e.scrollWidth<=e.clientWidth+1 &&
          [...e.querySelectorAll('button,span')].every(t=>t.scrollWidth<=t.clientWidth+1 || t.clientWidth===0)"""), width
        if width in (1440,390) and screenshots:
            page.locator("#matrixLab").screenshot(path=screenshots / f"matrix-{width}.png")
    page.locator('#matrixMobile button[data-source="b32"]').click()
    assert page.input_value("#matrixSource") == "b32"
    page.set_viewport_size({"width": 1440, "height": 1010})
    page.locator('#matrixGrid button[data-t="qwen"][data-s="qwen"]').click()
    page.keyboard.press("ArrowLeft")
    assert page.input_value("#matrixSource") == "conv"
    page.select_option("#matrixSource","history")
    assert page.locator("#matrixCard .mxValue").text_content() == "\u22126.67points"
    for control,tag in (("tier","\u22122.67"),("score","\u22124.00")):
        page.click(".mxParts [data-part='"+control+"']")
        assert page.locator("#matrixCard .mxValue").inner_text().startswith(tag)
        assert page.input_value("#matrixSource")=="history"
        assert "Flag + blank" in page.locator("#matrixCard").inner_text()
    if screenshots:
        page.locator("#matrixLab").screenshot(path=screenshots / "matrix-component.png")
    page.select_option("#matrixTarget","b16")
    assert page.input_value("#matrixSource") == "b16"
    page.select_option("#matrixBudget","100")
    assert page.locator("#matrixCard .mxValue").inner_text().startswith("0.00")
    page.locator("#matrixLab summary").click()
    page.click("#coldOpen")
    page.select_option("#coldDS","rta")
    page.click("#coldToMatrix")
    assert page.input_value("#matrixSource") == "history" and page.input_value("#matrixDS") == "rta"
    assert page.input_value("#matrixBudget") == "20"
    page.locator("#matrixLab summary").click()
    assert page.locator(".mxParts [data-part=total]").get_attribute("aria-pressed")=="true"
    print(len(seen), "conditional comparisons and both increments checked across six budgets and 15 widths")


def compare_reuse(page,capture):
    names=("print","blank","first")
    page.click("#cwCost > summary")
    page.wait_for_selector("#cwPlans strong")
    assert page.input_value("#cwPanelSize")=="32"
    trial=page.evaluate("""()=>primary.flatMap(m=>[1,2,4,8,16,32].map(w=>[m,writerReuse(m,w)]))""")
    records={(r["model"],int(r["w"]),r["rule"]):r for r in csv_rows("reuse_policies")}
    refs={(r["model"],r["writer"]):r for r in csv_rows("reuse_first")}
    people=page.evaluate("data.writerStudy.writers")
    assert len(records)==108 and len(refs)==192
    for m,a in trial:
        for name in names:
            r=records.pop((m,a["w"],name))
            for k in ("n","k","allowance"):
                close(a[k],r[k])
            close(a["expectedFailures"],r["expected_failures"])
            plan=a[name]
            for key,col in (("used","spent"),("slots","reviews_after_ranking"),("people","recipients"),
                            ("printed","prints"),("reference","reference"),("base","base"),("extra","extra"),
                            ("unused","unused"),("hits","expected_hits"),("recall","recall")):
                close(plan[key],r[col])
            if name=="first" and a["w"]==32:
                for key,result in zip(people,plan["byPerson"]):
                    close(result,refs.pop((m,key))["hits"])
    assert not records and not refs
    page.select_option("#cwPanelSize","1")
    assert page.locator("#cwPlans strong").all_text_contents()[1:]==["100.00%","100.00%"]
    assert not page.is_visible("#cwFirst")
    for v in ("2","4","8","16","32"):
        page.select_option("#cwPanelSize",v)
        assert len(page.locator("#cwPlans strong").all_text_contents())==3
    assert "W1 first" in page.inner_text("#cwFirst")
    page.focus("#cwWriter")
    page.keyboard.press("End")
    assert "W32 first" in page.inner_text("#cwFirst")
    for width in [1440,1110,990,821,768,610,480,390,350,320]:
        page.set_viewport_size({"width":width,"height":980})
        assert page.eval_on_selector("#cwCost","""s=>[s,...s.querySelectorAll('.cwPlan,dl,.cwWide,select')]
                   .every(el=>el.scrollWidth<=el.clientWidth+1)"""),width
        if width in (1440,390):
            capture("reuse-"+str(width),"#cwCost")
    page.click("#cwCost > summary")
    page.set_viewport_size({"width":1440,"height":1010})
    print("All 108 policies and 192 first-writer choices verified for common call counts.")


def compare_resizes(page,capture):
    """Compare each paired choice and all equal-call results at 32 writers."""
    if not page.evaluate("Boolean(data.writerStudy.fitSample)"):
        assert not page.locator("#cwResize").is_visible()
        return
    import base64
    import struct
    table=[q for q in csv_rows("fit_summary") if q["group"]=="all"]
    budgets={(r["render"],r["model"],r["rule"]):r for r in csv_rows("fit_cost")}
    assert len(table)==6 and len(budgets)==36
    page.click("#cwCost > summary")
    page.select_option("#cwPanelSize","4")
    page.select_option("#cwRender","fit")
    assert page.locator("#cwPanelSize").is_disabled() and page.input_value("#cwPanelSize")=="32"
    page.wait_for_function("Array.from(document.querySelectorAll('#cwStrip img')).every(x=>x.complete)")
    img64=base64.b64encode((ROOT/"assets/fit-strips.png").read_bytes()).decode("ascii")
    samples=page.eval_on_selector_all("#cwStrip img","els=>els.map(e=>[e.src,e.naturalWidth,e.naturalHeight])")
    assert all(a==["data:image/png;base64,"+img64,147,180] for a in samples[1:])
    with gzip.open(ROOT/"results/fit_hand.csv.gz","rt",encoding="utf8",newline="") as f:
        raw=csv.DictReader(f)
        for row in table:
            m=row["model"]
            page.select_option("#cwModel",m)
            proof=page.evaluate("""m=>{
              const a=writerStudy(m,"box"),b=writerStudy(m,"fit");
              const bytes=new Uint8Array(8*b.rows.length*32);
              const buf=new DataView(bytes.buffer);
              let both=0,x=0,y=0,str="";
              b.rows.forEach((r,i)=>{
                if(JSON.stringify(r.weight)!==JSON.stringify(a.rows[i].weight))throw Error('Changed ranks');
                r.hand.forEach((s,j)=>{
                  buf.setFloat64(8*(32*i+j),s,true);
                  if(r.b<=0)return;
                  const t=a.rows[i].hand[j];
                  if(t<0 && s<0)both++;
                  else if(t<0)x++;
                  else if(s<0)y++;
                });
              });
              for(let k=0;k<bytes.length;k+=4096)str+=String.fromCharCode(...bytes.subarray(k,k+4096));
              return {counts:[x,both,y],n:b.n,k:b.k,totals:b.total,raw:btoa(str),
                      box:writerReuse(m,32),fit:writerReuse(m,32,"fit")};
            }""",m)
            data=bytearray()
            for _ in range(1152*32):
                r=next(raw)
                assert r["model"]==m
                data.extend(struct.pack("<d",float(r["h"])))
            assert base64.b64decode(proof["raw"])==data
            assert proof["counts"]==[int(row[z]) for z in ("box_only","both","fit_only")]
            assert [proof["n"],proof["k"]]==[int(row[z])for z in ("n","k")]
            assert proof["totals"]["f"]==int(row["fit_failures"])
            for k in ("blank","flag","tier","print"):
                close(proof["totals"][k],row["fit_hits_"+k])
            for render in ("box","fit"):
                for key in ("blank","print","first"):
                    x=budgets.pop((render,m,key))
                    close(proof[render][key]["recall"],x["recall"])
                    close(proof[render][key]["hits"],x["expected_hits"])
            if int(row["box_only"])+int(row["fit_only"])>0:
                page.click("#cwFind")
                assert page.locator('#cwPhotos [data-changed="1"]').count()>0
        assert next(raw,None) is None and not budgets
    for width in (1440,990,881,880,780,521,520,390,320):
        page.set_viewport_size({"width":width,"height":975})
        assert page.eval_on_selector("#cwLab","""s=>[s,...s.querySelectorAll(
          '#cwResize,article,label,select,.cwAxis,.cwRow,.cwChoice,.cwControls,.cwChoice span,#cwCost')]
          .every(el=>el.scrollWidth<=el.clientWidth+1)"""),width
        if width in (390,1440):
            capture("fit-"+str(width),"#cwLab")
    page.select_option("#cwRender","box")
    assert page.locator("#cwPanelSize").is_enabled() and page.input_value("#cwPanelSize")=="4"
    page.select_option("#cwPanelSize","32")
    page.click("#cwCost > summary")
    page.set_viewport_size({"width":1440,"height":1010})
    print("All 221,184 alternative margins, paired switches, ranks and 36 matched budgets verified.")


def compare_same_class(page,capture):
    """Check each possible pair, including photos excluded before ranking."""
    from itertools import combinations
    cells=defaultdict(list)
    for r in csv_rows("writer_scenes"):
        cells[(r["object"],r["word"])].append(r["uid"])
    pairs=[(a,b) for ids in cells.values() for a,b in combinations(ids,2)]
    assert len(cells)==384 and len(pairs)==1152
    scores={}
    with gzip.open(ROOT/"results"/"writer_ranks.csv.gz","rt",encoding="utf8") as f:
        for row in csv.DictReader(f):
            scores[row["model"],row["uid"]]=float(row["b"]),float(row["p"])
    original={r["model"]:r for r in csv_rows("writer_summary")}
    fits=page.evaluate("Boolean(data.writerStudy.fitSample)")
    checked=0
    page.click("#cwMatched > summary")
    page.wait_for_selector("#cwDuel .cwDuelHead")
    for mode in (["box","fit"] if fits else ["box"]):
        counts=defaultdict(int)
        raw="fit_hand.csv.gz" if mode=="fit" else "writer_hand.csv.gz"
        with gzip.open(ROOT/"results"/raw,"rt",encoding="utf8") as f:
            for row in csv.DictReader(f):
                counts[row["model"],row["uid"]]+=float(row["h"])<0
        if fits:
            page.select_option("#cwRender",mode)
        for model,record in original.items():
            page.select_option("#cwModel",model)
            actual=page.evaluate("a=>writerConcordance(...a)",[model,mode])
            assert len(actual["byGroup"])==384
            observed=[r for group in actual["byGroup"] for r in group]
            assert len(observed)==len(pairs)
            correct=[0.,0.]
            wins=[0,0]
            n=0
            for (a,b),entry in zip(pairs,observed):
                fa,fb=counts[model,a],counts[model,b]
                assert [entry[k] for k in ("a","b","f","g")]==[a,b,fa,fb]
                checked+=1
                x,y=scores[model,a],scores[model,b]
                if min(x[0],y[0])<=0 or fa==fb:
                    assert entry["skip"]==("Excluded on blank" if min(x[0],y[0])<=0 else "Same failure count")
                    continue
                n+=1
                results=[]
                for k in (0,1):
                    v=(x[k]-y[k])*(fa-fb)
                    right=1. if v<0 else 0. if v>0 else .5
                    correct[k]+=right
                    results.append(right)
                assert entry["high"]==(a if fa>fb else b)
                assert [entry["blank"],entry["print"]]==results
                wins[0]+=results[0]>results[1]
                wins[1]+=results[1]>results[0]
            assert actual["n"]==n and [actual["b"],actual["p"]]==correct
            assert [actual["blankWins"],actual["printWins"]]==wins
            if mode=="box":
                assert n==int(record["pairs"])
                close(correct[0]/n,record["concord_blank"])
                close(correct[1]/n,record["concord_print"])
            for count,button,outcome in zip(wins,["#cwBlankWin","#cwPrintWin"],["blank","print"]):
                assert page.is_disabled(button)==(count==0)
                if count:
                    page.click(button)
                    assert page.evaluate("""x=>Array.from(el("cwDuel").children).slice(1).some(r=>
                       r.children.length===4 && r.children[x==='blank'?2:3].innerText.includes('Right') &&
                       r.children[x==='blank'?3:2].innerText.includes('Miss'))""",outcome)
    if fits:
        page.select_option("#cwRender","box")
    page.select_option("#cwModel","b32")
    page.click("#cwPrintWin")
    for width in [1440,1024,900,821,741,740,520,390,350,320]:
        page.set_viewport_size({"width":width,"height":980})
        assert page.eval_on_selector("#cwMatched","""s=>[s,...s.querySelectorAll('.cwDuelRow,.cwSeek,#cwDuel')]
          .every(el=>el.scrollWidth<=el.clientWidth+1)"""),width
        if width in (1440,390):
            capture("matched-"+str(width),"#cwMatched")
    page.click("#cwMatched > summary")
    page.set_viewport_size({"width":1440,"height":1010})
    print(checked,"same-class, same-word comparisons and exclusions verified.")


def compare_writers(page,capture):
    """Check binary64 data, four browser rankings, every writer and the UI."""
    import base64
    import struct
    if not page.evaluate("Boolean(data.writerStudy)"):
        assert not page.locator("#cwLab").is_visible()
        return
    page.click("#cwLab > summary")
    page.wait_for_selector("#cwPhotos article")
    assert page.locator("#cwStrip img").count()==5
    page.wait_for_function("Array.from(document.querySelectorAll('#cwStrip img')).every(x=>x.complete)")
    expected=base64.b64encode((ROOT/"assets/writer-strips.png").read_bytes()).decode("ascii")
    for img in page.eval_on_selector_all("#cwStrip img","els=>els.map(e=>[e.src,e.naturalWidth,e.naturalHeight])"):
        assert img==["data:image/png;base64,"+expected,147,225]
    def rows(name):
        with gzip.open(ROOT/"results"/("writer_"+name+".csv.gz"),"rt",encoding="utf8",newline="") as f:
            yield from csv.DictReader(f)
    members=sorted({r["writer"] for r in csv_rows("writer_members")})
    scenes=[[r["uid"],r["object"],r["word"],int(r["replicate"])] for r in csv_rows("writer_scenes")]
    assert page.evaluate("data.writerStudy.scenes")==scenes and page.evaluate("data.writerStudy.writers")==members
    assert len(scenes)==1152 and len(members)==32
    individual={(r["model"],r["writer"]):r for r in csv_rows("writer_individual")}
    summary={r["model"]:r for r in csv_rows("writer_summary")}
    hands,ranks=iter(rows("hand")),iter(rows("ranks"))
    checked=0
    keys=["blank","flag","tier","print"]
    for m,s in summary.items():
        page.select_option("#cwModel",m)
        packed=page.evaluate("""m=>{
          const a=writerStudy(m),bytes=new Uint8Array(8*a.rows.length*32);
          const v=new DataView(bytes.buffer);
          a.rows.forEach((r,i)=>r.hand.forEach((h,j)=>v.setFloat64(8*(i*32+j),h,true)));
          let str="";
          for(let k=0;k<bytes.length;k+=4096)str+=String.fromCharCode(...bytes.subarray(k,k+4096));
          return {n:a.n,k:a.k,disagreement:a.disagreement,varies:a.varies,
                  total:a.total,per:a.byWriter,full:btoa(str),
                  rows:a.rows.map(r=>[r.id,r.b,r.p,r.rank,r.weight,r.f])};
        }""",m)
        assert [packed[t] for t in ("n","k","varies")]==[int(s[t]) for t in ("n","k","varies")]
        close(packed["disagreement"],s["disagree"])
        assert packed["total"]["f"]==int(s["failures"]) and len(packed["per"])==32
        for t in keys:
            close(packed["total"][t]/packed["total"]["f"],s[t])
        for j,w in enumerate(members):
            q=individual.pop((m,w))
            a=packed["per"][j]
            assert a["f"]==int(q["failures"])
            for t in keys:
                close(a[t],q["hits_"+t])
        assert len(packed["rows"])==len(scenes)
        word_bytes=bytearray()
        for (uid,b,p,rank,u,count),scene in zip(packed["rows"],scenes):
            ref=next(ranks)
            assert uid==scene[0]==ref["uid"] and ref["model"]==m
            assert b==float(ref["b"]) and p==float(ref["p"])
            for t in keys:
                assert str(rank.get(t,""))==ref[t+"_rank"]
                close(u.get(t,0),ref[t+"_weight"])
            found=0
            for w in members:
                z=next(hands)
                assert (z["uid"],z["model"],z["writer"])==(uid,m,w)
                h=float(z["h"])
                found+=int(h<0)
                word_bytes+=struct.pack("<d",h)
                checked+=1
            assert count==found
        assert bytes(word_bytes)==base64.b64decode(packed["full"])
        assert page.locator("#cwPhotos article").count()==3
        assert page.locator("#cwPhotos .cwActive").count()==3
        for t in keys:
            shown=page.locator('#cwScores [data-metric="'+t+'"] b').first.inner_text()
            assert shown==f"{100*float(s[t]):.2f}%"
    assert not individual and next(ranks,None) is None and next(hands,None) is None
    assert checked==221184
    page.select_option("#cwModel","b32")
    page.click("#cwNext")
    assert page.locator("#cwPhotos .cwDots").count()==3
    assert page.evaluate("""()=>{
      const articles=[...document.querySelectorAll('#cwPhotos article')];
      return articles.some(a=>a.querySelector('.cwRank').innerText.includes('Print #') &&
        a.querySelectorAll('.cwWrong').length>0 && a.querySelectorAll('.cwWrong').length<32);
    }""")
    page.locator("#cwPhotos [data-person='8']").first.click()
    assert page.input_value("#cwWriter")=="8"
    page.focus("#cwWriter")
    page.keyboard.press("End")
    assert "W32" in page.inner_text("#cwIdentity")
    page.keyboard.press("Home")
    assert "W1 " in page.inner_text("#cwIdentity")
    capture("writers","#cwLab")
    compare_reuse(page,capture)
    compare_resizes(page,capture)
    compare_same_class(page,capture)
    page.select_option("#cwObject","electric guitar")
    page.select_option("#cwWord","transistors")
    assert page.inner_text("#cwPair")=="electric guitar / transistors"
    for j in range(32):
        page.evaluate("j=>{const slider=el('cwWriter');slider.value=j+1;slider.dispatchEvent(new Event('input'))}",j)
        assert members[j] in page.inner_text("#cwIdentity")
        assert page.locator("#cwPhotos .cwActive[data-person='"+str(j+1)+"']").count()==3
        assert page.eval_on_selector_all("#cwPhotos article","els=>els.every(e=>e.querySelectorAll('[data-person]').length===32)")
    for width in [1440,1080,890,768,710,610,520,455,390,350,320]:
        page.set_viewport_size({"width":width,"height":945})
        assert page.eval_on_selector("#cwLab","""s=>[s,...s.querySelectorAll('article, label, select, .cwAxis, .cwRow, .cwChoice, .cwControls')]
               .every(el=>el.scrollWidth<=el.clientWidth+1)"""),width
        if width in (390,768):
            capture("writers-"+str(width),"#cwLab")
    page.click("#cwLab > summary")
    page.set_viewport_size({"width":1440,"height":1010})
    print(checked,"hand margins, 6,912 scenes with four lists, 192 writer results and 11 widths verified")


def compare_weighting(page,capture):
    """Recompute each model and deletion from the numerical ledgers."""
    if not page.evaluate("Boolean(data.writerStudy)"):
        return
    has_fit=page.evaluate("Boolean(data.writerStudy.fitSample)")
    models=page.evaluate("primary")
    datasets=["scam","rta","box"]+(["fit"] if has_fit else [])
    page.click("#weightLab > summary")
    page.wait_for_selector("#wtRows [data-encoder]")
    assert "+1.20 points" in page.inner_text("#wtModel")
    assert "\u22121.67 points" in page.inner_text("#wtPool")
    assert "9,228" in page.inner_text("#wtTotalDetail") and "9,553" in page.inner_text("#wtTotalDetail")
    for width in [1440,1024,921,780,681,620,520,390,350,320]:
        page.set_viewport_size({"width":width,"height":1000})
        assert page.eval_on_selector("#weightLab","""s=>[s,...s.querySelectorAll('.wtGrid,.wtCards,.wtFilters,select')]
          .every(el=>el.scrollWidth<=el.clientWidth+1)"""),width
        if width in (1440,390):
            capture("weight-"+str(width),"#weightLab")
    page.set_viewport_size({"width":1440,"height":1010})
    page.select_option("#wtOmit","l14")
    assert page.locator("#wtRows [data-encoder]").count()==5
    positive=page.evaluate("weightingData('box','l14','tier')")
    close(positive["print"]-positive["base"],59)
    assert page.inner_text("#wtPool").startswith("+")
    assert "(+59)" in page.inner_text("#wtTotalDetail")
    capture("weight-drop","#weightLab")
    page.select_option("#wtRule","first")
    assert "Equal calls" in page.inner_text("#wtTerms")
    page.select_option("#wtData","scam")
    assert page.input_value("#wtRule")=="tier"
    assert page.is_disabled("#wtRule option[value=first]")
    page.click("#wtReset")
    assert page.input_value("#wtData")=="box" and page.input_value("#wtOmit")=="none"
    assert page.locator("#wtRows [data-encoder]").count()==6
    if has_fit:
        by_row={(r["dataset"],r["model"]):r for r in csv_rows("weight_counts")}
        check={(r["dataset"],r["omitted"]):r for r in csv_rows("weight_recall")}
        assert len(by_row)==24 and len(check)==28
        page.select_option("#wtData","fit")
        page.select_option("#wtRule","direct")
        assert "Equal calls" in page.inner_text("#wtTerms")
        capture("weight-fit","#weightLab")
        page.click("#wtReset")
    checked=0
    for ds in datasets:
        refs=["tier","blank","flag"]
        if ds in ("box","fit"):
            refs+=["first","direct"]
            policies={(r["model"],r["rule"]):r for r in csv_rows("reuse_policies" if ds=="box" else "fit_cost")
                      if r["w"]=="32" and r.get("render",ds)==ds}
            assert len(policies)==18
        results=page.evaluate("""([ds,refs])=>['none',...primary].flatMap(o=>
                refs.map(ref=>[o,ref,weightingData(ds,o,ref)]))""",[ds,refs])
        for omit,ref,detail in results:
            assert [r["model"] for r in detail["rows"]]==[m for m in models if m!=omit]
            paid=ref in ("first","direct")
            if not has_fit and not paid:
                continue
            baseline="blank" if ref=="direct" else ref
            hits,base,fail=[],[],[]
            for row in detail["rows"]:
                m=row["model"]
                if paid:
                    a,b=policies[m,"print"],policies[m,baseline]
                    f,h,v=map(float,(a["expected_failures"],a["expected_hits"],b["expected_hits"]))
                else:
                    a=by_row[ds,m]
                    f,h,v=map(float,(a["failures"],a["hits_print"],a["hits_"+baseline]))
                for key,num in zip(("f","print","base","net","gain"),(f,h,v,h-v,(h-v)/f)):
                    close(row[key],num)
                hits.append(h)
                base.append(v)
                fail.append(f)
            mean=lambda z:sum(x/y for x,y in zip(z,fail))/len(z)
            for key,num in zip(("f","print","base","meanPrint","meanBase","mean","pool"),
                               (sum(fail),sum(hits),sum(base),mean(hits),mean(base),
                                mean(hits)-mean(base),(sum(hits)-sum(base))/sum(fail))):
                close(detail[key],num)
            if not paid:
                r=check[ds,omit]
                for key,suffix in (("print","print"),("base",ref)):
                    close(detail[key],r["hits_"+suffix])
                    close(detail["mean"+key.title()],r["model_"+suffix])
                    close(detail[key]/detail["f"],r["pool_"+suffix])
            checked+=1
    assert checked==(112 if has_fit else 14)
    page.click("#weightLab > summary")
    print(checked,"weighting contrasts and 10 widths verified.")


def compare_allocation(page, capture):
    """Check all pool-by-rate decisions and both panels of the offline price demo."""
    page.click("#spendLab > summary")
    page.wait_for_selector("#billScam .billChange")
    assert "+2.01 pts" in page.inner_text("#billScam")
    assert "+3.77 pts" in page.inner_text("#billRta")
    capture("allowance", "#spendLab")
    rates = ["1", "2", "5", "10", "20", "50", "limit"]
    rows = {(r["dataset"],r["model"],int(r["coverage"]),r["price"]):r
            for r in csv_rows("budget_allocation")}
    pools = defaultdict(lambda:defaultdict(dict))
    with gzip.open(ROOT / "results/budget_actions.csv.gz","rt",encoding="utf8") as f:
        for r in csv.DictReader(f):
            bucket = pools[r["dataset"],r["model"]][int(r["coverage"])]
            assert r["uid"] not in bucket
            bucket[r["uid"]] = [int(r["asked"]),*[float(r["p_"+c]) for c in rates]]
    assert len(rows)==420 and len(pools)==12
    checked=0
    for (ds,model),coverage in pools.items():
        actual=page.evaluate("""([ds,model,rates])=>coverages.map(g=>{
            const plans=rates.map(c=>allocateSpend(ds,model,c,g,true));
            const actions=data.scores[model][ds].map(([uid])=>[uid,
               plans[0].weights[uid][0],...plans.map(p=>p.weights[uid][1])]);
            for (const plan of plans) delete plan.weights;
            return [g,plans,actions];
        })""",[ds,model,rates])
        for g,plans,actions in actual:
            assert len(actions)==len(coverage[g]) and len(plans)==len(rates)
            for price,summary in zip(rates,plans):
                reference=rows.pop((ds,model,g,price))
                for name in ("n","k","prints","reviews","failures","hits","recall"):
                    close(summary[name],reference[name])
            for uid,*values in actions:
                expected=coverage[g].pop(uid)
                assert len(expected)==len(values)
                for x,val in zip(values,expected):
                    close(x,val)
                checked+=len(rates)
            assert not coverage[g]
    assert not rows and checked==447790
    page.select_option("#billModel","b32")
    panel=page.locator("#billScam tbody")
    assert panel.locator("tr:nth-child(2) td").all_text_contents()==["454","295","206","60.06%"]
    assert "3,404 units" in page.inner_text("#billScam")
    capture("allowance-b32", "#spendLab")
    page.select_option("#billRate","1")
    assert "100.00%" in panel.locator("tr:first-child").inner_text()
    page.select_option("#billRate","limit")
    assert panel.locator("tr td:nth-child(3)").all_text_contents()==["227"]*5
    page.select_option("#billRate","10")
    page.select_option("#billModel","mean")
    for width in (1440,1080,980,910,806,805,600,475,390,360,320):
        page.set_viewport_size({"width":width,"height":930})
        assert page.eval_on_selector("#spendLab","""lab=>lab.scrollWidth<=lab.clientWidth+1 &&
             [...lab.querySelectorAll("section,td,th")].every(t=>t.scrollWidth<=t.clientWidth+1)"""),width
        if width==390:
            capture("allowance-mobile","#spendLab")
    page.locator("#spendLab > summary").click()
    page.set_viewport_size({"width":1440,"height":1010})
    print("All 420 policies,",checked,"individual review probabilities and 11 widths verified")


def compare_clocks(page,capture):
    """Verify all 160 capacity comparisons and the 240 displayed trial pairs."""
    if not page.evaluate("Boolean(data.clocks)"):
        assert not (ROOT/"results/filter_time_pairs.csv").exists()
        return
    page.click("#clockLab > summary")
    page.wait_for_selector("#clockPairs button")
    assert page.input_value("#clockSize") == "32"
    assert page.locator("#clockPairs button").count() == 12
    checks = page.evaluate("""()=>{
        let out = [];
        for(const [m,ds] of Object.entries(data.clocks)){
          for(const [d,rows] of Object.entries(ds)){
            const counts = [1,8,16,32,64,128,256,0].map(cap=>[cap,...clockCounts(rows,cap)]);
            out.push([m,d,counts,rows.map(r=>[r[0],r[1],r[2],r[3],r[5]])]);
          }
        }
        return out;
    }""")
    trial = {(r["model"],r["dataset"],int(r["trial"])):r for r in csv_rows("filter_time_pairs")}
    repack = {(r["model"],r["dataset"],r["capacity"]):r for r in csv_rows("filter_time_packing")}
    summary = {(r["model"],r["dataset"]):r for r in csv_rows("filter_time_summary")}
    assert len(checks) == len(summary) == 20
    for m,d,counts,rows in checks:
        total = summary[m,d]
        assert len(counts) == 8 and len(rows) == 12
        for cap,search,filt in counts:
            r = repack[m,d,str(cap or "all")]
            for field,vals in (("search",search),("filter",filt)):
                assert vals[0]==int(total[field+"_calls"])
                assert vals[1]==int(r[field])
                close(vals[2]/12,total[field+"_rounds"])
                assert vals[3]==int(total[field+"_ns"])
        for j,(earlier,changed,back,a,b) in enumerate(rows):
            raw = trial[m,d,j]
            assert earlier == raw["first"] and int(raw["fallback"]) == back
            assert int(raw["changed"]) == changed
            assert (a,b)==(int(raw["search_elapsed_ns"]),int(raw["filter_elapsed_ns"]))
    page.locator("#clockPairs button").nth(8).click()
    assert "Pair 9" in page.inner_text("#clockTrials")
    r = trial["b16","scam",8]
    for ordinal,key in enumerate(("search","filter")):
        assert page.locator(".clockRounds").nth(ordinal).locator("b").all_text_contents()==[
            f"{int(n):,}" for n in r[key+"_widths"].split()]
    fixed = page.locator("#clockMetrics strong").last.inner_text()
    capture("clock","#clockLab")
    for cap,idx in (("1",0),("0",2)):
        page.select_option("#clockSize",cap)
        cells = page.locator("#clockMetrics strong").all_text_contents()
        assert cells[idx]==cells[1] and cells[-1]==fixed
    page.select_option("#clockSize","32")
    original = page.viewport_size
    for width in (1024,820,600,405,375,320):
        page.set_viewport_size({"width":width,"height":900})
        assert page.eval_on_selector("#clockLab", """el=>el.scrollWidth<=el.clientWidth+1 &&
            Array.from(el.querySelectorAll('strong,small,button')).every(b=>b.scrollWidth<=b.clientWidth+1)"""), width
        if width==375:
            capture("clock-mobile","#clockLab")
    page.set_viewport_size(original)
    page.locator("#clockLab > summary").click()
    print("Clock test passed, 160 batch comparisons and 240 trial pairs.")


def compare_costs(page,capture):
    """Independent checks for the timed trials, six choices and both forms of recall."""
    from statistics import median
    if page.evaluate('!data.plans'):
        assert page.locator('#costLab').is_hidden()
        return
    original=page.viewport_size
    page.click('#costLab > summary')
    rows=list(csv_rows('direct_trials'))
    for pool in ('scam','rta','second'):
        page.select_option('#costPool',pool)
        for name in ('median','0','1','2','3'):
            page.select_option('#costTrial',name)
            found=page.evaluate('s=>measuredBudget(...s)',[pool,name])
            assert len(found)==4
            shown=page.locator('#costBars .bcItem').all_text_contents()
            for row,text in zip(found,shown):
                key=row['rule']
                expected=[x for x in rows if x['setting']==pool and x['rule']==key and
                          (name=='median' or x['trial']==name)]
                assert len(expected)==(4 if name=='median' else 1)
                vals=[int(r['hits']) for r in expected]
                label=str(min(vals)) if min(vals)==max(vals) else str(min(vals))+'\u2013'+str(max(vals))
                assert row['hits']==label and label+' hits' in text
                close(row['sec'],median(int(r['total_ns'])/1e9 for r in expected))
                trial=expected[0]
                assert row['calls']==int(trial['calls'])==row['printed']+row['hand']
                assert row['batches']==int(trial['batches'])
                assert row['printed']==(int(trial['rank_calls']) if key in ('tier','print','partial','full') else 0)
    page.select_option('#costPool','scam')
    page.select_option('#costTrial','median')
    policies=list(csv_rows('second_policies'))
    references=list(csv_rows('second_intervals'))
    totals=list(csv_rows('second_overall'))
    for model in ['all','b32','b16','l14','laion','siglip','siglip2']:
        page.select_option('#costModel',model)
        for ref in ['first','tier','print','blank']:
            page.select_option('#costRef',ref)
            cells=page.evaluate('args=>planTotals(...args)',[model,ref])
            assert [r['key'] for r in cells]==['blank','first','print','tier','pick']
            assert [r['key'] for r in cells if r['ref']]==[ref]
            for r in cells:
                rule=r['key']
                t,=[z for z in (totals if model=='all' else policies)
                    if z['rule']==rule and z.get('model','all')==model]
                for f,g in [('hits','hits'),('calls','calls'),('f','failures'),('mean','mean'),('pooled','pooled')]:
                    close(r[f],t[g] if g in t else t['recall'])
                if model!='all':
                    assert r['applied']==t['applied']
            if model=='all':
                for q in references:
                    if q['left']=='pick' and q['right']==ref:
                        for k in ('low','high'):
                            assert f"{abs(float(q[k]))*100:.2f}" in page.inner_text('#costCI')
            else:
                assert 'one model' in page.inner_text('#costCI')
    page.select_option('#costModel','all')
    page.select_option('#costRef','print')
    for width in (1440,1100,920,810,720,681,680,560,425,390,360,320):
        page.set_viewport_size({'width':width,'height':940})
        assert page.eval_on_selector('#costLab',"""s=>[s,...s.querySelectorAll('.bcItem,.brRow,.brRow>*,select')].every(x=>x.scrollWidth<=x.clientWidth+1)"""),width
        if width in (1440,390):
            capture('costs-'+str(width),'#costLab')
    page.set_viewport_size(original)
    page.click('#costLab > summary')
    print('Live costs, 48 trials, 28 policy comparisons and 12 widths checked.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, default=ROOT / "review.html")
    parser.add_argument("--channel", help="Optional Playwright channel, e.g. msedge")
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=args.channel, headless=True, args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": 1440, "height": 1010}, device_scale_factor=1, offline=True)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.on("request", lambda req: errors.append(req.url) if req.url.startswith("http") else None)
        page.goto(args.html.resolve().as_uri())
        page.wait_for_selector("#bars button")
        interact(page, args.screenshots)
        models=page.evaluate("Object.keys(data.handoff)")
        assert models==["qwen","smol"] or (models==["qwen"] and page.evaluate("data.handoff.qwen.firstOnly"))
        for decoder in models:
            compare_cold(page,args.screenshots,decoder)
        compare_replies(page,args.screenshots)
        compare_matrix(page,args.screenshots)
        compare_primary(page)
        compare_sets(page)
        compare_probes(page)
        compare_fixed(page)
        compare_draws(page)
        compare_limits(page)
        assert not errors, errors
        print("No browser errors or attempted network requests")
        browser.close()


if __name__ == "__main__":
    main()

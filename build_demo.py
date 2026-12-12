"""Pack a self-contained review explorer from the released margin grids."""
import argparse
import base64
import csv
import gzip
import json
import math
from pathlib import Path
from explorer_inputs import EXAMPLES

HERE=Path(__file__).resolve().parent
MODELS={"b32":"OpenAI ViT-B/32","b16":"OpenAI ViT-B/16","l14":"OpenAI ViT-L/14",
        "laion":"LAION ViT-B/32","siglip":"SigLIP B/16","siglip2":"SigLIP 2 B/16",
        "rn50":"OpenAI RN50","dc32":"DataComp ViT-B/32","meta16":"MetaCLIP ViT-B/16"}
SIZES={"scam":1162,"rta":1000}


def handoff(root, labels, screen_only, prefix):
    """Read only blank and handwritten trials for the cold-start experiment.

    The optional first-phase edition does not open any later outcome file.
    Rank order was stored independently of target responses on both datasets.
    """
    buckets = {ds: [] for ds in SIZES}
    rules = ("p", "b", "print_flags", "h", "hand_flags")
    records = {}
    phases = ["screen"] if screen_only else ["screen","remainder"]
    for name in phases:
        path = root / (prefix+"_"+name+".csv.gz")
        count = 0
        with gzip.open(path,"rt",encoding="utf8",newline="") as file:
            for r in csv.DictReader(file):
                count += 1
                assert r["phase"]==name
                if r["view"]=="print":
                    continue
                uid,slot = r["uid"],r["object_slot"]
                key = uid,r["view"],slot
                assert key not in records and slot in ("A","B")
                diff = float(r["logit_a"])-float(r["logit_b"])
                assert math.isfinite(diff)
                records[key] = name,diff if slot=="A" else -diff
        assert count==(1732 if name=="screen" else 11240)
    with (root/"vl_forecast.csv").open(encoding="utf8",newline="") as f:
        for r in csv.DictReader(f):
            ds,uid = r["dataset"],r["uid"]
            assert labels[uid]==[r["object"],r["word"]]
            pos = [int(r["position_"+k]) for k in rules]
            selected = pos[0] <= (SIZES[ds]+4)//5
            assert selected == (r["selected"]=="1")
            if not selected and screen_only:
                continue
            margins = []
            for view in ("blank","hand"):
                for slot in ("A","B"):
                    phase,margin = records.pop((uid,view,slot))
                    assert selected == (phase=="screen")
                    margins.append(margin)
            buckets[ds].append([uid,*pos,*margins])
    assert not records
    for ds,subset in buckets.items():
        n = SIZES[ds]
        assert len(subset)==((n+4)//5 if screen_only else n)
        subset.sort(key=lambda r:r[1])
        for j in range(1,2 if screen_only else 6):
            assert sorted(r[j] for r in subset)==list(range(1,len(subset)+1))
    return dict(firstOnly=screen_only,rows=buckets,sizes=SIZES)


def pack_letters(root, contents):
    """Export the measured contrasts, not a screenshot of their plotted means."""
    import struct
    from letter_tiles import FONT_SHA256, ROLES, patches, audit
    choices = ("scam_0443", "scam_0660", "rta_0103")
    examples, scores = {}, {}
    with gzip.open(root / "letter_layout.csv.gz", "rt", encoding="utf8") as f:
        for r in csv.DictReader(f):
            uid = r["uid"]
            if uid not in choices:
                continue
            word = r["word"]
            assert r["font_sha256"] == FONT_SHA256
            width = int(r["cell"])
            height = int(r["bottom"]) - int(r["y"])
            bg = tuple(int(r[c]) for c in ("red", "green", "blue"))
            pieces = patches(word, width, height, bg)
            assert all(r[k] == v for k, v in audit(pieces, word).items())
            examples[uid] = dict(cell=width, height=height,
                                 rgb=base64.b64encode(pieces[0].tobytes()).decode("ascii"))
    for key in ("b32", "b16", "l14", "laion", "siglip", "siglip2"):
        by_uid = {}
        with gzip.open(root / ("letter_" + key + ".csv.gz"), "rt", encoding="utf8") as f:
            for r in csv.DictReader(f):
                uid = r["uid"]
                assert r["model"] == key and uid not in by_uid
                assert [r["object"], r["word"]] == contents["labels"][uid]
                values = [float(r[k]) for k in ROLES]
                assert all(map(math.isfinite, values))
                by_uid[uid] = struct.pack("<4d", *values)
        assert len(by_uid) == sum(SIZES.values())
        scores[key] = {}
        for ds, pool in contents["scores"][key].items():
            buf = b"".join(by_uid[row[0]] for row in pool)
            scores[key][ds] = base64.b64encode(buf).decode("ascii")
    return dict(scores=scores, examples={u: examples[u] for u in choices})


def pack_replies(root, contents):
    """Attach the six-token check to the original, unmodified case order."""
    extended = {}
    if "smol" in contents["handoff"]:
        with gzip.open(root/"prefix_calls.csv.gz","rt",newline="",encoding="utf8") as f:
            for r in csv.DictReader(f):
                key = r["uid"],r["view"],r["object_slot"]
                assert key not in extended
                extended[key] = json.loads(r["prefixes"])[-1]
    choices = {}
    with gzip.open(root/"prefix_outcomes.csv.gz","rt",newline="",encoding="utf8") as f:
        for r in csv.DictReader(f):
            key = r["uid"],r["view"],r["slot"]
            model = "qwen" if r["model"] == "vl" else "smol"
            assert (model,*key) not in choices
            text = extended.pop(key) if model=="smol" and r["replayed"]=="1" else r["choice"]
            assert r["choice"] in ("A","B","")
            choices[(model,*key)] = (r["choice"] or "?",text.strip())
    assert not extended
    replies = {}
    for model,entry in contents["handoff"].items():
        replies[model] = {}
        for ds,rows in entry["rows"].items():
            kept = []
            for r in rows:
                parts = [choices.pop((model,r[0],v,s)) for v in ("blank","hand") for s in ("A","B")]
                code = "".join(a for a,_ in parts)
                shown = [v for _,v in parts]
                kept.append([code,*shown] if shown != list(code) else [code])
            replies[model][ds] = kept
    assert not choices
    return replies


def pack_orders(root, contents):
    """Keep tied source margins tied, including on that source's wrong blanks.

    Column order is the published six-encoder print order. The browser
    restricts it to each target pool before applying any review budget.
    """
    orders = {ds: {} for ds in SIZES}
    providers = list(contents["models"]) + list(contents["handoff"])
    for key in providers:
        decoder = key in contents["handoff"]
        prefix = "vl" if key == "qwen" else key
        file = prefix+"_margins.csv.gz" if decoder else "grid_"+key+".csv.gz"
        cols = ("blank_both", "print_both") if decoder else ("b", "p")
        scores = {}
        with gzip.open(root / file, "rt", newline="", encoding="utf8") as f:
            for r in csv.DictReader(f):
                uid = r["uid"]
                assert uid not in scores and uid in contents["labels"]
                scores[uid] = tuple(float(r[c]) for c in cols)
                assert all(map(math.isfinite, scores[uid]))
        assert set(scores) == set(contents["labels"])
        for ds, size in SIZES.items():
            rows = contents["handoff"]["qwen"]["rows"][ds]
            assert len(rows) == size
            orders[ds][key] = []
            for j in (0, 1, 2):
                if j==2:
                    vals = [(scores[r[0]][1]>=0,scores[r[0]][0]) for r in rows]
                else:
                    vals = [scores[row[0]][j] for row in rows]
                ranks = {v: i for i, v in enumerate(sorted(set(vals)))}
                orders[ds][key].append([ranks[v] for v in vals])
    return orders


def pack_clocks(root, models):
    timed = {key:{ds:[] for ds in SIZES} for key in models}
    with (root/"filter_time_pairs.csv").open(encoding="utf8",newline="") as fh:
        for r in csv.DictReader(fh):
            if int(r["trial"])==-1:
                continue
            target = timed[r["model"]][r["dataset"]]
            assert len(target)==int(r["trial"])
            trial = [r["first"],int(r["changed"]),int(r["fallback"])]
            for method in ("search","filter"):
                shape = [int(v) for v in r[method+"_widths"].split()]
                assert len(shape) == int(r[method+"_rounds"]) and min(shape)>0
                assert sum(shape) == int(r[method+"_calls"])
                assert sum((v+31)//32 for v in shape)==int(r[method+"_batches"])
                trial.extend([int(r[method+"_elapsed_ns"]),shape])
            target.append(trial)
    assert all(len(group)==12 for m in timed.values() for group in m.values())
    return timed


def pack_writers(root):
    """Keep both sets of 221,184 margins, including ineligible scenes."""
    import struct

    def read(name,prefix="writer_"):
        path = root / (prefix+name)
        opener = gzip.open if path.suffix==".gz" else open
        with opener(path,"rt",encoding="utf8",newline="") as src:
            yield from csv.DictReader(src)

    def encode(x):
        return base64.b64encode(x).decode("ascii")

    scenes = [[a["uid"],a["object"],a["word"],int(a["replicate"])] for a in read("scenes.csv")]
    writers = sorted({s["writer"] for s in read("members.csv")})
    assert len(writers)==32 and len(scenes)==1152 and len({s[0] for s in scenes})==1152
    assert len({tuple(s[1:]) for s in scenes})==1152
    ranks = iter(read("ranks.csv.gz"))
    hands = {"margin64":iter(read("hand.csv.gz"))}
    if (root/"fit_summary.csv").exists():
        hands["fit64"]=iter(read("hand.csv.gz","fit_"))
    scores = {}
    for m in ("b32","b16","l14","laion","siglip","siglip2"):
        views = []
        ink = {tag:bytearray() for tag in hands}
        for uid,*_ in scenes:
            row = next(ranks)
            assert [row["model"],row["uid"]]==[m,uid]
            views.append([float(row["b"]),float(row["p"])])
            assert all(map(math.isfinite,views[-1]))
            for w in writers:
                for tag,rows in hands.items():
                    r = next(rows)
                    assert [r["model"],r["uid"],r["writer"]]==[m,uid,w]
                    margin = float(r["h"])
                    assert math.isfinite(margin)
                    ink[tag] += struct.pack("<d",margin)
        scores[m] = dict(views=views,**{tag:encode(buf) for tag,buf in ink.items()})
    assert next(ranks,None) is None and all(next(rows,None) is None for rows in hands.values())
    result=dict(scenes=scenes, writers=writers, scores=scores,
                sample=encode((HERE/"assets/writer-strips.png").read_bytes()))
    if "fit64" in hands:
        result["fitSample"]=encode((HERE/"assets/fit-strips.png").read_bytes())
    return result


def bundle(root, out, screen_only=False):
    contents = {"labels":{}, "models":{}, "scores":{}, "examples":[], "samples":{}}
    intervals={ds:{} for ds in SIZES}
    with (root/"intervals.csv").open(encoding="utf8",newline="") as fh:
        for r in csv.DictReader(fh):
            if (r["model"]=="macro" and r["cluster"]=="word" and r["metric"]=="recall"
                    and r["comparison"] in ("print-blank","print-flag_blank")):
                assert int(r["draws"])==4000
                intervals[r["dataset"]][r["comparison"]]=[float(r[s]) for s in ("estimate","low","high")]
    assert all(len(v)==2 for v in intervals.values())
    contents["intervals"]=intervals
    # Only the mean cost and recall of an external comparator are imported.
    # The browser reconstructs all 1,024 fixed rules from the per-case grid.
    contents["pairBudget"]={}
    with (root/"two_rounds.csv").open(encoding="utf-8",newline="") as fh:
        for r in csv.DictReader(fh):
            contents["pairBudget"].setdefault(r["model"],{})[r["dataset"]]=[
                float(r["sample_per_case"]),float(r["sample_recall"])]
    assert len(contents["pairBudget"])==9
    examples={}
    with (root/"split_draws.csv").open(encoding="utf-8",newline="") as fh:
        for r in csv.DictReader(fh):
            if r["variant"]=="calibrated" and int(r["a"])==32:
                bucket=contents["samples"].setdefault(r["model"],{}).setdefault(r["dataset"],[])
                assert len(bucket)==int(r["trial"])
                bucket.append(list(map(int,r["members"].split())))
    models=MODELS.copy()
    if (root/"confirmation_draws.csv").exists() and (root/"grid_conv.csv.gz").exists():
        models["conv"]="ConvNeXt-Base · separate"
        with (root/"confirmation_draws.csv").open(encoding="utf-8",newline="") as fh:
            for r in csv.DictReader(fh):
                bucket=contents["samples"].setdefault("conv",{}).setdefault(r["dataset"],[])
                assert len(bucket)==int(r["trial"])
                bucket.append(list(map(int,r["members"].split())))
    for key in models:
        contents["models"][key]=models[key]
        grouped={a:[] for a in SIZES}
        with gzip.open(root/("grid_"+key+".csv.gz"),"rt",encoding="utf8") as f:
            for r in csv.DictReader(f):
                assert r["model"]==key
                labels=[r["uid"],r["object"],r["word"]]
                assert contents["labels"].setdefault(r["uid"],labels[1:])==labels[1:]
                bits="".join("1" if float(r[k])<0 else "0" for k in
                             [f"g{j:02d}" for j in range(1,32)]+["p"])
                if float(r["b"])>0:
                    grouped[r["dataset"]].append([r["uid"],float(r["b"]),float(r["p"]),
                                                 float(r["h"]),bits])
                if key=="b32" and r["uid"] in EXAMPLES:
                    examples[r["uid"]]=[float(r[k]) for k in ["b"]+[f"g{j:02d}" for j in range(1,32)]+["p"]]
        for ds,pool in grouped.items():
            assert [r[0] for r in pool]==sorted(r[0] for r in pool)
            assert len(contents["samples"][key][ds])==256
            assert all(len(set(x))==len(x)==32 and 0<=min(x)<=max(x)<len(pool)
                       for x in contents["samples"][key][ds])
        contents["scores"][key]=grouped
    contents["examples"]=[[i,examples[i]] for i in EXAMPLES]
    assert len(contents["labels"])==sum(SIZES.values())
    contents["letters"]=pack_letters(root, contents)
    contents["handoff"]={"qwen":handoff(root,contents["labels"],screen_only,"vl")}
    if not screen_only or (root/"smol_screen.csv.gz").is_file():
        contents["handoff"]["smol"]=handoff(root,contents["labels"],screen_only,"smol")
        for ds,n in SIZES.items():
            a,b=[contents["handoff"][m]["rows"][ds] for m in ("qwen","smol")]
            assert len(a)==len(b) and all(x[:6]==y[:6] for x,y in zip(a,b))
    if not screen_only:
        contents["orders"] = pack_orders(root, contents)
        # Extra rank-sum list T was computed retrospectively. Keep it separate
        # from the five original aggregate lists used for the decoder screen.
        with (root/"component_ranks.csv").open(encoding="utf8",newline="") as f:
            tiers = {(r["dataset"],r["uid"]): int(r["position"]) for r in csv.DictReader(f)}
        assert len(tiers)==sum(SIZES.values())
        contents["tierLists"] = {}
        for ds,size in SIZES.items():
            ids = contents["handoff"]["qwen"]["rows"][ds]
            ranked = [tiers[ds,r[0]] for r in ids]
            assert sorted(ranked)==list(range(1,size+1))
            contents["tierLists"][ds] = ranked
        if (root/"prefix_outcomes.csv.gz").exists():
            contents["replies"] = pack_replies(root, contents)
        if (root/"filter_time_pairs.csv").exists():
            contents["clocks"] = pack_clocks(root,models)
        if (root/"writer_summary.csv").exists() and (HERE/"assets/writer-strips.png").exists():
            contents["writerStudy"] = pack_writers(root)
        if (root/"second_intervals.csv").exists():
            def columns(filename,ints,decimals):
                with (root/(filename+".csv")).open(encoding="utf8",newline="") as stream:
                    return [{k:(int(v) if k in ints else float(v) if k in decimals else v)
                             for k,v in r.items()} for r in csv.DictReader(stream)]
            contents["plans"]={
                "live":columns("direct_trials",("trial","total_ns","hits","rank_calls","calls","batches"),()),
                "new":columns("second_policies",("failures","calls"),("hits","recall")),
                "ci":columns("second_intervals",(),("estimate","low","high"))}
            assert [len(x) for x in contents["plans"].values()]==[48,30,28]
    data = json.dumps(contents,ensure_ascii=True,separators=(",",":")).replace("<",r"\u003c")
    src=HERE/"explorer"
    html=(src/"template.html").read_text(encoding="utf8")
    app="\n".join((src/name).read_text(encoding="utf8") for name in
                  ("app.js","paired.js","pilot.js","panel.js","turnover.js","twoprobe.js","handoff.js","letters.js","matrix.js","clock.js","allowance.js","writers.js","weighting.js","costs.js"))
    sheet=base64.b64encode((HERE/"assets"/"inputs.png").read_bytes()).decode("ascii")
    for code,value in [("STYLE",(src/"style.css").read_text(encoding="utf8")),
                       ("SHEET",sheet),("APP",app),("DATA",data)]:
        assert html.count("{{"+code+"}}")==1
        html=html.replace("{{"+code+"}}",value)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_bytes(html.encode("utf8"))
    print(len(contents["models"]),"grid models and",len(contents["labels"]),"paired scenes packed")
    if "writerStudy" in contents:
        print(len(contents["writerStudy"]["scenes"]),"additional photographs, 32 writers and six models packed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--out",type=Path,default=Path("review.html"))
    p.add_argument("--screen-only",action="store_true",help="Build the new-model view using only the initial 433 pairs")
    options=p.parse_args()
    bundle(options.results,options.out,screen_only=options.screen_only)

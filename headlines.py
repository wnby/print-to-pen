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
    paths = read("grid_paths")
    for ds_key in ("scam","rta"):
        ds = rows(binary, dataset=ds_key)
        value("scenes", int(ds[0]["total"]), digits=0)
        value("flag_coverage_pct", avg(ds, "flag_recall", 6))
        value("flag_rate_pct", avg(ds, "flag_rate", 6))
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
            for method in ("full","four","source","oracle","search","print","blank"):
                value(panel+"."+method+"_pct",avg(rows(grid,**subset,method=method),"recall",n))
            value(panel+".pilot64_pct",avg(rows(pilots,**subset),"recall",n))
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

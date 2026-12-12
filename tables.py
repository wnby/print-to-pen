"""Write LaTeX table bodies directly from verified CSVs."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from paired_data import MODELS

PANELS = [("main", MODELS), ("extra", ("rn50","dc32","meta16"))]
DS = ("scam", "rta")
LONG = {"scam": "SCAM", "rta": "RTA-100-Triplet"}
DISPLAY = {"b32": "OpenAI B/32", "b16": "OpenAI B/16", "l14": "OpenAI L/14",
           "laion": "LAION B/32", "siglip": "SigLIP", "siglip2": "SigLIP 2",
           "rn50": "OpenAI RN50", "dc32": "DataComp B/32", "meta16": "MetaCLIP B/16"}


def read(name):
    return pd.read_csv(RES / (name + ".csv"), float_precision="round_trip")


def dump(name, lines):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / (name + ".tex")).write_bytes(("\n".join(lines) + "\n").encode("utf8"))


def row(values):
    return " & ".join(str(a) for a in values) + r" \\"


def pct(value, digits=1):
    return f"{100*value:.{digits}f}"


def em(t):
    return r"\textbf{" + str(t) + "}"


def main_rows():
    binary = read("binary").query('prompt == "ensemble"').set_index(["dataset", "model"])
    ranking = read("ranking").query('prompt == "ensemble" and sample == "own"')
    r = ranking.set_index(["dataset", "model", "method"]).sort_index()
    ci = read("intervals").query('cluster == "word" and metric == "recall" and comparison == "print-blank"')
    ci = ci.set_index(["dataset", "model"])
    lines = []
    for ds in DS:
        if lines:
            lines.append(r"\midrule")
        lines += [r"\multicolumn{12}{@{}l}{\textit{" + LONG[ds] + "}}" + r" \\"]
        for model in (*MODELS, "macro"):
            interval = ci.loc[ds, model]
            differences = [f"$+{pct(interval.estimate,2)}$",
                           f"$[{pct(interval.low,2)}, {pct(interval.high,2)}]$"]
            if model == "macro":
                lines.append(r"\cmidrule(l){7-12}")
                metrics = ranking[ranking.dataset.eq(ds)].groupby("method").recall.mean()
                fields = [em("Mean"), "", "", "", "", ""]
            else:
                c = binary.loc[ds, model]
                metrics = r.loc[(ds, model)].recall
                fields = [DISPLAY[model], int(c.n), int(r.loc[(ds, model, "print")].k),
                          int(c.failures), int(c.printed), int(c.both)]
            places = 2 if model == "macro" else 1
            body = [pct(metrics[s], places) for s in ["blank", "flag", "flag_blank", "print"]]
            body[-1] = em(body[-1])
            lines.append(row(fields + body + differences))
    dump("primary", lines)


def comparison():
    d = read("macro").query('prompt == "ensemble" and sample == "own"').set_index(["dataset", "method"])
    rows = []
    for name, label in [
            ("random","Random"), ("area","Larger region"), ("blank","Blank margin"),
            ("shift",r"Print change $p-b$"), ("generic","Generic change"),
            ("flag","Print flag"), ("flag_blank",r"Flag, then blank"),
            ("print","Print margin"), ("midpoint","Score midpoint"),
            ("x25",r"Image at 25\%"), ("x50",r"Image at 50\%"), ("x75",r"Image at 75\%"),
            ("transfer_ls","Source LS"), ("transfer_logit","Source logistic")]:
        if name in ("print", "transfer_ls"):
            rows.append(r"\midrule")
        cells = [label, *[pct(d.loc[(ds, name), stat]) for ds in DS for stat in ("recall", "auroc", "ap")]]
        rows.append(row([em(c) for c in cells] if name == "print" else cells))
    dump("scores", rows)


def build():
    main_rows()
    comparison()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("paper/tables"))
    args = p.parse_args()
    RES, OUT = args.results, args.out
    build()

"""Freeze cross-model lists from existing encoder outputs. Standard library only."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
from io import StringIO
from itertools import groupby
import math
from pathlib import Path


COLLECTIONS = {"scam": 1162, "rta": 1000}
MODELS = ("b32", "b16", "l14", "laion", "siglip", "siglip2")
KEYS = ("b", "p", "h", "print_flags", "hand_flags")
FIELDS = ("dataset", "uid", "object", "word", "tie", *KEYS, *("position_"+k for k in KEYS), "selected")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tie(uid):
    return hashlib.sha256(("print-to-pen:v1:"+uid).encode("utf8")).hexdigest()


def midranks(mapping):
    """Twice the 1-indexed average rank within an exact numerical tie."""
    seen = 0
    result = {}
    for _, group in groupby(sorted(mapping, key=mapping.get), key=mapping.get):
        ids = list(group)
        for uid in ids:
            result[uid] = 2 * seen + len(ids) + 1
        seen += len(ids)
    assert sum(result.values()) == seen * (seen+1)
    return result


def forecast(root, dataset):
    n = COLLECTIONS[dataset]
    grouped = defaultdict(dict)
    with gzip.open(root/(dataset+".csv.gz"), "rt", newline="", encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["prompt"] != "ensemble":
                continue
            uid, model = row["uid"], row["model"]
            if row["dataset"] != dataset or not uid or model in grouped[uid]:
                raise ValueError("Duplicate or missing case")
            grouped[uid][model] = row
    if len(grouped) != n:
        raise ValueError("Missing data in the original panel")
    records = {}
    for uid in sorted(grouped):
        cases = grouped[uid]
        if set(cases) != set(MODELS):
            raise ValueError("Unexpected reference models")
        (obj, word), = {(r["object"], r["word"]) for r in cases.values()}
        records[uid] = dict(dataset=dataset, uid=uid, object=obj, word=word, tie=tie(uid),
                            b=0, p=0, h=0, print_flags=0, hand_flags=0)
    for model in MODELS:
        margins = {}
        for key in ("b", "p", "h"):
            margins[key] = {uid: float(pool[model][key]) for uid, pool in grouped.items()}
            if not all(math.isfinite(x) for x in margins[key].values()):
                raise ValueError("Nonfinite source score")
            for uid, rank in midranks(margins[key]).items():
                records[uid][key] += rank
        for uid, row in records.items():
            if margins["b"][uid] > 0:
                row["print_flags"] -= int(margins["p"][uid] < 0)
                row["hand_flags"] -= int(margins["h"][uid] < 0)
    rows = list(records.values())
    if len({r["tie"] for r in rows}) != n:
        raise ValueError("Ambiguous tie order")
    for key in KEYS:
        for pos, row in enumerate(sorted(rows, key=lambda r: (r[key], r["tie"])), 1):
            row["position_"+key] = pos
    for row in rows:
        row["selected"] = int(row["position_p"] <= (n+4)//5)
    return rows


def serialize(root):
    out = StringIO()
    data = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
    data.writeheader()
    for dataset in COLLECTIONS:
        rows = forecast(root, dataset)
        data.writerows(rows)
    return out.getvalue().encode("utf8")


def checked(root):
    path = root/"vl_forecast.csv"
    if path.read_bytes() != serialize(root):
        raise ValueError("The committed forecast and the reference scores differ")
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--create", action="store_true", help="Create only if no list exists yet")
    args = parser.parse_args()
    path = args.results/"vl_forecast.csv"
    if args.create:
        frozen = serialize(args.results)
        with path.open("xb") as f:
            f.write(frozen)
    observed = checked(args.results)
    print(checksum(path))
    for ds in COLLECTIONS:
        pool = [r for r in observed if r["dataset"] == ds]
        print(ds, len(pool), sum(int(a["selected"]) for a in pool))

"""Stand-alone check using only the Python standard library.

Rebuild every primary ranking from the separate object and foil cosines.
This program deliberately does not import any of the analysis code.
"""
import csv
import gzip
from collections import defaultdict
from itertools import groupby
from math import ceil, isclose
from pathlib import Path
from statistics import mean
import sys


def check(path):
    by_key = {}
    for name, n in (("scam", 1162), ("rta", 1000)):
        with gzip.open(path / (name + ".csv.gz"), "rt", encoding="utf8") as all_rows:
            for row in csv.DictReader(all_rows):
                tag = name, row["prompt"], row["model"]
                group = by_key.setdefault(tag, {})
                assert row["dataset"] == name and row["uid"] not in group
                vals = []
                for view in ("b", "p", "h"):
                    margin = float(row[view + "_obj"]) - float(row[view + "_word"])
                    assert abs(float(row[view]) - margin) < 1e-12 and margin != 0
                    vals.append(margin)
                group[row["uid"]] = vals
        assert all(len(rows) == n for key, rows in by_key.items() if key[0] == name)
    assert len(by_key) == 24
    with (path / "ranking.csv").open(encoding="utf8") as f:
        expected = {(r["dataset"], r["prompt"], r["model"], r["sample"], r["method"]): r
                    for r in csv.DictReader(f)}
    with (path / "binary.csv").open(encoding="utf8") as f:
        counts = {(r["dataset"], r["prompt"], r["model"]): r for r in csv.DictReader(f)}
    result = defaultdict(list)
    num = 0
    for key, group in by_key.items():
        common = set.intersection(*[{uid for uid, (b, p, h) in d.items() if b > 0}
                                    for k, d in by_key.items() if k[:2] == key[:2]])
        for mode in ("own", "common"):
            triples = [v for uid, v in group.items() if v[0] > 0 and (mode == "own" or uid in common)]
            n = len(triples)
            f = sum(h < 0 for b, p, h in triples)
            k = ceil(n / 5)
            if mode == "own":
                row = counts[key]
                assert int(row["n"]) == n and int(row["failures"]) == f
                for name, pflag, hflag in (("both", True, True), ("neither", False, False),
                                           ("print_only", True, False), ("hand_only", False, True)):
                    assert int(row[name]) == sum((p < 0) == pflag and (h < 0) == hflag for b, p, h in triples)
            for method, get in (
                ("blank", lambda b, p: b), ("print", lambda b, p: p),
                ("flag", lambda b, p: int(p >= 0)), ("midpoint", lambda b, p: b + p),
                ("shift", lambda b, p: p - b), ("flag_blank", lambda b, p: (p >= 0, b))):
                sorted_rows = sorted((get(b, p), int(h < 0)) for b, p, h in triples)
                total = seen = positives = wins = 0
                for _, block in groupby(sorted_rows, key=lambda pair: pair[0]):
                    vals = [v for _, v in block]
                    mass = sum(vals)
                    total += mass * min(len(vals), max(k - seen, 0)) / len(vals)
                    wins += (positives + mass / 2) * (len(vals) - mass)
                    seen += len(vals)
                    positives += mass
                obs = expected[key + (mode, method)]
                assert int(obs["n"]) == n and int(obs["k"]) == k and int(obs["failures"]) == f
                for item, value in [("hits", total), ("recall", total/f), ("precision", total/k),
                                    ("auroc", wins / (f * (n-f)))]:
                    assert isclose(float(obs[item]), value, abs_tol=1e-8), (key, mode, item, value)
                num += 1
                if mode == "own" and key[1] == "ensemble":
                    result[(key[0], method)].append(total/f)
    for ds in ("scam", "rta"):
        a = result[(ds, "print")]
        b = result[(ds, "blank")]
        print(ds, "blank %.6f print %.6f difference %.6f higher in %d of %d" %
              (mean(b), mean(a), mean(a)-mean(b), sum(x > y for x, y in zip(a, b)), len(a)))
    print("Independent checks passed for", num, "rankings")


if __name__ == "__main__":
    check(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))

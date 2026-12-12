"""Read the ranking comparison directly from the model responses.

Run with Python 3.9 or later. No packages, network or model weights are needed.
The two photo collections use one handwritten outcome per scene. The
crossed test uses 32, with the same review list applied to each writer.
"""
import argparse
import csv
import gzip
from collections import Counter, defaultdict
from fractions import Fraction
from math import isfinite
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parent / "results"
MODELS = ("b32", "b16", "l14", "laion", "siglip", "siglip2")
RULES = {
    "Blank":       lambda b, p: b,
    "Flag":        lambda b, p: p >= 0,
    "Flag+blank":  lambda b, p: (p >= 0, b),
    "Print":       lambda b, p: p,
}


def read(name):
    with gzip.open(RESULTS / (name + ".csv.gz"), "rt", encoding="utf8") as stream:
        yield from csv.DictReader(stream)


def inputs(study):
    """Separate ranking information from failures. A case is one model and photo."""
    scores, failures = defaultdict(dict), Counter()
    crossed = study in ("writers", "fit")
    if crossed:
        responses = read("writer_ranks")
        handwriting = read("fit_hand" if study == "fit" else "writer_hand")
    else:
        responses = (r for r in read(study) if r["prompt"] == "ensemble")
        handwriting = (r for r in read(study) if r["prompt"] == "ensemble")
    expected = 1152 if crossed else {"scam": 1162, "rta": 1000}[study]
    inputs_seen = set()
    for r in responses:
        key = r["model"], r["uid"]
        assert key not in inputs_seen
        inputs_seen.add(key)
        b, p = float(r["b"]), float(r["p"])
        assert isfinite(b) and isfinite(p)
        if b > 0:
            scores[r["model"]][r["uid"]] = b, p
    versions = defaultdict(set)
    for r in handwriting:
        key = r["model"], r["uid"]
        w = r.get("writer", "")
        h = float(r["h"])
        assert isfinite(h) and w not in versions[key]
        versions[key].add(w)
        if h < 0:
            failures[key] += 1
    assert len(inputs_seen) == 6 * expected and inputs_seen == set(versions)
    people = next(iter(versions.values()))
    assert len(people) == (32 if crossed else 1)
    assert all(group == people for group in versions.values())
    return scores, failures


def chances(scores, rule, k):
    """The cutoff may be tied. Divide the remaining slots equally."""
    keys = {photo: rule(b, p) for photo, (b, p) in scores.items()}
    cutoff = sorted(keys.values())[k - 1]
    before = sum(x < cutoff for x in keys.values())
    ties = sum(x == cutoff for x in keys.values())
    share = Fraction(k - before, ties)
    return {i: share if x == cutoff else int(x < cutoff) for i, x in keys.items()}


def compare(study, omit=None):
    scores, failures = inputs(study)
    assert set(scores) == set(MODELS) and (omit is None or omit in MODELS)
    recalls, totals = defaultdict(list), Counter()
    count = 0
    title = "BOX" if study == "writers" else study.upper()
    print(f"\n{title:<8} {'N':>5} {'K':>5} {'F':>7}", *(f"{r:>11}" for r in RULES))
    for m in MODELS:
        if m == omit:
            continue
        pool = scores[m]
        n = len(pool)
        k = (n + 4) // 5
        f = sum(failures[m, i] for i in pool)
        assert f > 0
        count += f
        for name, rule in RULES.items():
            u = chances(pool, rule, k)
            assert sum(u.values()) == k
            hits = sum(weight * failures[m, i] for i, weight in u.items())
            recalls[name].append(Fraction(hits, f))
            totals[name] += hits
        print(f"{m:<8} {n:>5} {k:>5} {f:>7}", *(f"{100*float(v[-1]):>10.2f}%" for v in recalls.values()))
    averages = {name: mean(values) for name, values in recalls.items()}
    print(f"{'Equal models':<28}", *(f"{100*float(v):>10.2f}%" for v in averages.values()))
    print(f"{'Equal failures':<20} {count:>7}", *(f"{100*float(totals[r]/count):>10.2f}%" for r in RULES))
    for other in ("Blank", "Flag+blank"):
        gain = averages["Print"] - averages[other]
        net = totals["Print"] - totals[other]
        print(f"  Print minus {other}: {100*float(gain):+.2f} points per model,"
              f" {100*float(net/count):+.2f} points pooled, {float(net):+.2f} hits")
    return averages


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omit", choices=MODELS, help="Leave one model out of all aggregates")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable Python assertions")
    print("N = correct blanks, K = review slots per list, F = handwritten failures")
    if args.omit:
        print("Omitting", args.omit)
    for study in ("scam", "rta", "writers", "fit"):
        compare(study, args.omit)

"""Read the ranking comparison directly from the model responses.

Run with Python 3.9 or later. No packages, network or model weights are needed.
The two photo collections use one handwritten outcome per scene. The
crossed test uses 32, with the same review list applied to each writer.
"""
import csv
import gzip
from collections import Counter, defaultdict
from fractions import Fraction
from math import isfinite
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parent / "results"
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
    if study == "writers":
        responses = read("writer_ranks")
        handwriting = read("writer_hand")
    else:
        responses = (r for r in read(study) if r["prompt"] == "ensemble")
        handwriting = (r for r in read(study) if r["prompt"] == "ensemble")
    expected = {"scam": 1162, "rta": 1000, "writers": 1152}[study]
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
    assert len(people) == (32 if study == "writers" else 1)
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


def compare(study):
    scores, failures = inputs(study)
    assert len(scores) == 6
    pooled = defaultdict(list)
    print(f"\n{study.upper():<8} {'N':>5} {'K':>5} {'F':>7}", *(f"{r:>11}" for r in RULES))
    for m in ("b32", "b16", "l14", "laion", "siglip", "siglip2"):
        pool = scores[m]
        n = len(pool)
        k = (n + 4) // 5
        f = sum(failures[m, i] for i in pool)
        assert f > 0
        for name, rule in RULES.items():
            u = chances(pool, rule, k)
            assert sum(u.values()) == k
            hits = sum(weight * failures[m, i] for i, weight in u.items())
            pooled[name].append(Fraction(hits, f))
        print(f"{m:<8} {n:>5} {k:>5} {f:>7}", *(f"{100*float(v[-1]):>10.2f}%" for v in pooled.values()))
    averages = {name: mean(values) for name, values in pooled.items()}
    print(f"{'Mean recall':<28}", *(f"{100*float(v):>10.2f}%" for v in averages.values()))
    for other in ("Blank", "Flag+blank"):
        gain = averages["Print"] - averages[other]
        print(f"  Print minus {other}: {100*float(gain):+.2f} percentage points")
    return averages


if __name__ == "__main__":
    print("N = correct blanks, K = review slots per list, F = handwritten failures")
    for study in ("scam", "rta"):
        compare(study)
    if (RESULTS / "writer_hand.csv.gz").exists():
        compare("writers")
    else:
        print("\nThe optional writer ledger is absent. Only the paired collections were computed.")

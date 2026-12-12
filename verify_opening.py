"""Compare the CPU replication with the GPU ledger. Only the standard library is needed."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import gzip
from itertools import combinations
import math
from pathlib import Path

IMAGES = ("scam_0443", "scam_0772", "scam_0660", "scam_0076")
MIDS = [f"g{k:02d}" for k in range(1, 32)]


def read(path):
    with gzip.open(path, "rt", encoding="utf8", newline="") as src:
        return list(csv.DictReader(src))


def sign(x):
    return (x > 0) - (x < 0)


def review(ledger, key):
    eligible = {uid for uid in ledger if ledger[uid]["b"] > 0}
    k = (len(eligible) + 4) // 5
    cutoff = sorted(ledger[uid][key] for uid in eligible)[k-1]
    ahead = {i for i in eligible if ledger[i][key] < cutoff}
    equal = {i for i in eligible if ledger[i][key] == cutoff}
    weight = Fraction(k - len(ahead), len(equal))
    w = {i: 1 if i in ahead else weight if i in equal else 0 for i in eligible}
    assert sum(w.values()) == k
    errors = {uid for uid in eligible if ledger[uid]["h"] < 0}
    flags = {uid for uid in eligible if ledger[uid]["p"] < 0}
    hits = sum(w[uid] for uid in errors)
    ranks = {uid: 1 + sum(ledger[j][key] < ledger[uid][key] for j in eligible)
             for uid in IMAGES if uid in eligible}
    info = dict(eligible=len(eligible), quota=k, errors=len(errors), flags=len(flags),
                overlap=len(flags & errors), hits=float(hits), ranks=ranks)
    return info, w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path, default=Path("results"))
    parser.add_argument("--cpu", type=Path, help="New scores, full or --photos-only")
    parser.add_argument("--tolerance", type=float, default=2e-5)
    args = parser.parse_args()
    original = {r["uid"]: r for r in read(args.results / "grid_b32.csv.gz") if r["dataset"] == "scam"}
    assert len(original) == 1162
    values = read(args.cpu or args.results / "opening_cpu.csv.gz")
    short = len(values) == 136
    ids = set(IMAGES) if short else set(original)
    visits = defaultdict(dict)
    for r in values:
        uid, key = r["uid"], r["view"]
        assert key not in visits[uid]
        visits[uid][key] = float(r["margin"])
    assert set(visits) == ids and (not short or args.cpu)
    reference = {}
    differences = []
    flips = []
    for uid in sorted(ids):
        fields = ["b", "p", "h"] + (MIDS if uid in IMAGES else [])
        assert set(visits[uid]) == set(fields)
        reference[uid] = {v: float(original[uid][v]) for v in fields}
        for key in fields:
            cpu, gpu = visits[uid][key], reference[uid][key]
            assert math.isfinite(cpu) and math.isfinite(gpu)
            differences.append((abs(cpu-gpu), uid, key))
            if sign(cpu) != sign(gpu):
                flips.append((uid, key))
    print("Compared", len(differences), "margins. Largest difference and scene:", max(differences))
    print("Changed signs", len(flips), flips[:5])
    for uid in IMAGES:
        grid = ["b"] + MIDS + ["p"]
        cpu, gpu = [next((j for j, k in enumerate(grid) if panel[uid][k] < 0), None)
                    for panel in (visits, reference)]
        print(uid, "first negative level on CPU and GPU:", cpu, gpu)
    if not short:
        for key in ("b", "p"):
            cpu, wc = review(visits, key)
            gpu, wg = review(reference, key)
            common = sorted(wc.keys() & wg.keys())
            swaps = sum(sign(visits[i][key]-visits[j][key]) != sign(reference[i][key]-reference[j][key])
                        for i,j in combinations(common, 2))
            moved = sum(wc.get(i, 0) != wg.get(i, 0) for i in ids)
            print(key, "on CPU:", cpu)
            if gpu != cpu:
                print(key, "on GPU:", gpu)
            print(key, "different order or tie:", swaps, "of", math.comb(len(common),2),
                  "pairs. Different inclusion weight:", moved)
            if not args.cpu:
                assert wc == wg and cpu == gpu, "Main example differs"
    if flips or max(differences)[0] > args.tolerance:
        raise SystemExit("See the reported score or sign differences.")


if __name__ == "__main__":
    main()

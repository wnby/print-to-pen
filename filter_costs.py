"""Account for every query above the minimum certificate using existing replays."""
import argparse
from collections import defaultdict
import csv
from io import StringIO
from pathlib import Path


def read(root, stem):
    with (root / (stem + ".csv")).open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def key(r):
    return r["panel"], r["dataset"], r["model"]


def cost_rows(root):
    fixed, samples = defaultdict(dict), defaultdict(list)
    for r in read(root, "exact_fixed"):
        j = int(r["first"])
        assert j not in fixed[key(r)] and int(r["pilot_calls"]) == 0
        fixed[key(r)][j] = int(r["calls"])
    for r in read(root, "exact_draws"):
        samples[key(r), int(r["a"])].append(r)
    assert len(fixed) == 18 and len(samples) == 72
    for record in read(root, "exact_summary"):
        a, n, c = map(int, (record["a"], record["n"], record["certificate"]))
        cost = fixed[key(record)]
        assert sorted(cost) == [1, 2, 4, 8, 16, 32]
        # Ties affect the displayed index only.
        j_best = min(cost, key=lambda j: (cost[j], -j))
        best = cost[j_best]
        other = "scam" if record["dataset"] == "rta" else "rta"
        source = fixed[record["panel"], other, record["model"]]
        j_source = min(source, key=lambda j: (source[j], -j))
        assert c <= best <= cost[32] == int(record["full_calls"])
        group = samples.pop((key(record), a))
        assert sorted(int(row["trial"]) for row in group) == list(range(256))
        choice = unused = spent = total = fall = best_count = 0
        for r in group:
            q = int(r["calls"])
            j = int(r["first"])
            pilot = int(r["pilot_calls"])
            # For fixed responses and j, the main selector repeats exactly
            # the fixed-j schedule, reusing the relevant pilot entries.
            assert 0 <= q - cost[j] <= pilot
            choice += cost[j] - best
            unused += q - cost[j]
            spent += pilot
            total += q
            best_count += (cost[j] == best)
            if int(r["fallback"]):
                fall += cost[j] - best
        m = len(group)
        structure = (best - c) * m
        assert structure + choice + unused == total - c * m
        assert abs(total / m - float(record["calls"])) < 1e-6
        assert 0 <= fall <= choice
        yield dict(panel=record["panel"], dataset=record["dataset"], model=record["model"],
                   a=a, n=n, draws=m, certificate=c, best_index=j_best, best_calls=best,
                   source_index=j_source, source_calls=cost[j_source],
                   best_draws=best_count, pilot_total=spent, pilot_reused=spent-unused,
                   fixed_excess_total=structure, choice_total=choice, fallback_choice_total=fall,
                   pilot_only_total=unused, calls_total=total,
                   fixed_excess=structure/(m*n), choice=choice/(m*n), pilot_only=unused/(m*n),
                   excess=(total-m*c)/(m*n), per_case=total/(m*n))
    assert not samples


def run(root, verify):
    rows = list(cost_rows(root))
    assert len(rows) == 72
    buf = StringIO(newline="")
    w = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    out = root / "filter_costs.csv"
    if verify:
        assert out.read_text(encoding="utf8") == buf.getvalue()
    else:
        out.write_bytes(buf.getvalue().encode("utf8"))
    print("Filter cost identity verified for", sum(r["draws"] for r in rows), "replays.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.results, args.verify)

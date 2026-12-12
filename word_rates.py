"""Count word choices in each cell of the print and handwriting matrix.

Every version of a word uses exactly the same photographs per model.
A rate within one cell is the mean of the six model-specific fractions.
These are frequencies of choosing the word, not recall of a review list.
"""
import argparse
import csv
from fractions import Fraction
import gzip
import io
from pathlib import Path
from statistics import mean


def read(name):
    with (gzip.open if name.suffix == ".gz" else open)(name, "rt", encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def count(scenes, models, writers, ranks, outcomes):
    """Return one numerator and denominator for every word, version and model."""
    assert len(writers) == len(set(writers)) and "print" not in writers
    words = dict.fromkeys(scenes.values())
    cases = {m: {} for m in models}
    for r in ranks:
        d = cases[r["model"]]
        uid = r["uid"]
        assert uid not in d
        d[uid] = {"print": float(r["p"]) < 0} if float(r["b"]) > 0 else None
    assert all(set(d) == set(scenes) for d in cases.values())
    ids = set(writers)
    seen = set()
    for r in outcomes:
        m, uid, w = r["model"], r["uid"], r["writer"]
        assert w in ids and (m, uid, w) not in seen
        seen.add((m, uid, w))
        d = cases[m][uid]
        if d is not None:
            d[w] = float(r["h"]) < 0
    assert len(seen) == len(models)*len(writers)*len(scenes)
    for word in words:
        photos = [i for i in scenes if scenes[i] == word]
        for w in ["print", *writers]:
            for m in models:
                eligible = [cases[m][i] for i in photos if cases[m][i] is not None]
                n = len(eligible)
                hits = sum(d[w] for d in eligible)
                yield word, w, m, len(photos), n, hits, hits/n if n else ""


def format_csv(root):
    m = ("b32", "b16", "l14", "laion", "siglip", "siglip2")
    members = list(read(root/"writer_members.csv"))
    people = sorted({d["writer"] for d in members})
    scenes = {r["uid"]: r["word"] for r in read(root/"writer_scenes.csv")}
    assert len(people) == 32 and len(scenes) == 1152 and len(members) == 384
    assert people[:4] == ["0052", "0053", "0057", "0058"]
    assert scenes["cw_0001"] == "paper" and next(iter(scenes.values())) == "paper"
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(("word","version","model","photos","eligible","word_wins","rate"))
    totals = {}
    for row in count(scenes, m, people, read(root/"writer_ranks.csv.gz"), read(root/"writer_hand.csv.gz")):
        assert row[3] == 96 and row[4] > 0, row
        totals.setdefault(row[:2], []).append(Fraction(row[5], row[4]))
        writer.writerow(row)
    assert len(totals) == 12*33 and all(len(v) == 6 for v in totals.values())
    for w in ["print", *people[:4]]:
        print("paper", w, f"{float(100*mean(totals['paper', w])):.4f}%")
    return out.getvalue().encode("utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    table = format_csv(a.results)
    path = a.results/"word_rates.csv"
    if a.verify:
        assert table == path.read_bytes()
    else:
        path.write_bytes(table)
    print("12 words x 33 versions x 6 models,", len(table.splitlines())-1, "records.")

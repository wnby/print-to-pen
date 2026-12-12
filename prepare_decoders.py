"""Create an empty target run with the exact historical inputs and no target outputs."""
import argparse
from pathlib import Path
import shutil

from vl_forecast import checked, checksum


SOURCE = Path(__file__).resolve().parent / "results"
HISTORY = ("scam.csv.gz", "rta.csv.gz", "vl_forecast.csv",
           "cluster_counts.csv.gz", "image_digests.csv.gz", "ranking.csv")
# The conditional source test needs the less common blank-incorrect rows too.
HISTORY += tuple("grid_" + m + ".csv.gz" for m in (
    "b32", "b16", "l14", "laion", "siglip", "siglip2", "rn50", "dc32", "meta16", "conv"
))
FROZEN = "1abdb28f666d1f1c4920303df94b01b3a1be0da039b0f7682e7b218447a7f81f"


def prepare(out):
    checked(SOURCE)
    if checksum(SOURCE / "vl_forecast.csv") != FROZEN:
        raise ValueError("The rankings differ from the published ones.")
    out.mkdir(parents=True, exist_ok=False)
    for name in HISTORY:
        shutil.copyfile(SOURCE / name, out / name)
        if checksum(out / name) != checksum(SOURCE / name):
            raise OSError("Copy failed for " + name)
    rows = checked(out)
    print(len(rows), "scenes,", sum(int(r["selected"]) for r in rows),
          "selected. No decoder results copied.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="A new directory for both targets")
    prepare(parser.parse_args().destination)

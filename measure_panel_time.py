"""Repeat the paired timing study on the nine dense checkpoints, one at a time."""
from argparse import ArgumentParser, Namespace
import gc
from pathlib import Path

import torch

from measure_time import run

ORDER = ("b32", "laion", "b16", "siglip", "siglip2", "rn50", "dc32", "meta16", "l14")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--endpoint", default="https://huggingface.co")
    p.add_argument("--only", nargs="+", choices=ORDER, default=ORDER)
    args = p.parse_args()
    for key in args.only:
        print("Timing", key, flush=True)
        folder = args.results / "timing" / key
        if (folder / "timing_outcomes.csv.gz").exists():
            raise FileExistsError("Completed run. Choose another results folder or --only.")
        run(Namespace(cache=args.cache, results=folder, endpoint=args.endpoint), key)
        gc.collect()
        torch.cuda.empty_cache()
        print("Finished", key, flush=True)

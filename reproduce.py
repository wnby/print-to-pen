"""Verify committed ledgers, or replay the entire CPU analysis in a temporary folder."""
import argparse
import csv
import gzip
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
PAPER = HERE / "paper"
RAW = ("patch_geometry.csv", "data.json", "live.json", "live_split.json",
       "timing_runs.csv", "timing_config.json", "confirmation_config.json","trace_inputs.json",
       "vl_forecast.csv", "vl_screen.json", "vl_remainder.json","smol_screen.json","smol_remainder.json",
       "prefix_calls.json", "config.json", "runs.csv", "writer_scenes.csv", "writer_members.csv",
       "writer_views.csv", "writer_patches.csv", "writer_issue.json", "writer_ink.json", "writer_measure.json",
       "fit_patches.csv", "fit_measure.json","writer_cpu.json",
       "second_scenes.csv", "second_members.csv", "second_choice.csv","second_views.csv",
       "second_issue.json","second_ink.json","second_measure.json","second_patches.csv",
       "direct_trials.csv","direct_time.json")
GENERATED = {"pilot_trace.csv.gz", "cluster_counts.csv.gz", "cluster_metrics.csv.gz", "crossed_counts.csv.gz",
             "letter_draws.csv.gz", "pilot_pair_draws.csv.gz","vl_draws.csv.gz","vl_margins.csv.gz",
             "smol_draws.csv.gz","smol_margins.csv.gz","stability_draws.csv.gz", "score_source_draws.csv.gz",
             "prefix_outcomes.csv.gz", "prefix_draws.csv.gz", "review_draws.csv.gz", "budget_actions.csv.gz", "budget_draws.csv.gz",
             "writer_cases.csv.gz", "writer_draws.csv.gz", "reuse_actions.csv.gz", "reuse_draws.csv.gz",
             "fit_draws.csv.gz", "component_draws.csv.gz", "second_draws.csv.gz"}
JOBS = ("analyze", "ordering", "bootstrap", "review_cost", "common_budget", "stress", "activation_summary", "scope",
        "relocation_summary", "grid_analysis", "pilot", "split_summary", "two_rounds", "exact_summary",
        "filter_costs", "timing_panel", "filter_clock", "confirmation_summary", "letter_summary", "pilot_pair","vl_summary","writers","reuse","word_rates","fit_summary","weighting","second_summary")


def run(name, *args, quiet=False):
    print("Running", name, flush=True)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1",
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    cmd = [sys.executable, "-B", str(HERE / (name + ".py")), *map(str, args)]
    subprocess.run(cmd, cwd=HERE, env=env, check=True, stdout=subprocess.DEVNULL if quiet else None)


def compare_csv(new, old):
    """Exact fields. Only last-place numerics and optimizer coefficients have tolerances."""
    if new.read_bytes() == old.read_bytes():
        return 0
    drift = 0
    with new.open(encoding="utf8", newline="") as a, old.open(encoding="utf8", newline="") as b:
        x, y = csv.reader(a), csv.reader(b)
        fields = next(x)
        if fields != next(y):
            raise ValueError(f"Column mismatch in {old.name}")
        for n, row in enumerate(x, 2):
            wanted = next(y, [])
            if len(row) != len(wanted) or len(row) != len(fields):
                raise ValueError(f"Shape mismatch in {old.name} row {n}")
            for key, actual, expected in zip(fields, row, wanted):
                if actual == expected:
                    continue
                fit = old.name == "transfer.csv" and key in {"logit_b", "logit_p", "intercept"}
                if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-7 if fit else 1e-10):
                    raise ValueError(f"{old.name} row {n} {key}: {actual} vs {expected}")
                drift += 1
        if next(y, None) is not None:
            raise ValueError(f"Missing rows in {new.name}")
    return drift


def compare_transfer_ranks(root, ref):
    """Guard every pairwise ordering (including ties) across logistic refits."""
    def fits(path):
        with (path / "transfer.csv").open(encoding="utf8", newline="") as f:
            return {(r["dataset"], r["prompt"], r["model"]):
                    tuple(float(r[k]) for k in ("logit_b", "logit_p", "intercept"))
                    for r in csv.DictReader(f)}

    def ranks(rows, fit):
        a, b, c = fit
        order = sorted((-(a * v + b * w + c), uid) for uid, v, w in rows)
        return [(uid, i > 0 and order[i-1][0] == value)
                for i, (value, uid) in enumerate(order)]

    fresh, original = fits(root), fits(ref)
    if len(original) != 24 or original.keys() != fresh.keys():
        raise ValueError("Incomplete list of transfer fits")
    pools = {k: [] for k in original}
    for ds in ("scam", "rta"):
        with gzip.open(ref / (ds + ".csv.gz"), "rt", encoding="utf8", newline="") as stream:
            for r in csv.DictReader(stream):
                if float(r["b"]) > 0:
                    pools[(ds, r["prompt"], r["model"])].append(
                        (r["uid"], float(r["b"]), float(r["p"])))
    for key, rows in pools.items():
        if not rows or ranks(rows, fresh[key]) != ranks(rows, original[key]):
            raise ValueError(f"Order or ties changed after logistic refit at {key}")
    print(f"Identical logistic orders and ties in {len(pools)} fits, {sum(map(len,pools.values()))} case scores.")


def verify(root):
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Run checks in ordinary Python with assertions enabled.")
    run("verify_sources")
    run("verify_opening",root)
    run("verify_writers",root)
    run("verify_reuse",root)
    run("verify_fit",root)
    run("verify_writer_cpu",root)
    run("verify_weighting",root)
    run("verify_second",root)
    run("verify_direct","--results",root,"--verify")
    run("verify_locations")
    run("word_rates","--results",root,"--verify")
    for program in ("verify_inputs", "verify_primary", "verify_ordering", "verify_resamples", "verify_review", "verify_budget",
                    "verify_search", "verify_extensions", "verify_split",
                    "verify_two_rounds", "verify_exact",
                    "verify_confirmation", "verify_letters", "verify_pilot_pair"):
        run(program, root)
    run("verify_vl",root)
    run("verify_vl",root,"--smol")
    run("verify_stability",root)
    run("verify_score_source",root)
    run("verify_components",root)
    run("verify_prefix",root)
    run("timing_panel", "--results", root, "--verify")
    run("filter_costs", "--results", root, "--verify")
    run("filter_clock", "--results", root, "--verify")
    run("headlines", "--results", root, "--verify")


def check_text(src, expected):
    if src.read_text(encoding="utf8") != expected.read_text(encoding="utf8"):
        raise ValueError("Text mismatch in " + expected.name)


def replay(work):
    root = work / "results"
    root.mkdir()
    for raw in RES.rglob("*"):
        if (raw.name.endswith(".csv.gz") or raw.name in RAW) and raw.name not in GENERATED:
            target = root / raw.relative_to(RES)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(raw, target)
    for name in JOBS:
        run(name, "--results", root, quiet=True)
    run("vl_summary","--results",root,"--smol",quiet=True)
    run("order_stability","--results",root,quiet=True)
    run("score_source","--results",root,quiet=True)
    run("components","--results",root,quiet=True)
    run("prefix_summary","--results",root,quiet=True)
    run("verify_writers",root,"--draws",quiet=True)
    run("verify_reuse",root,"--draws",quiet=True)
    run("verify_fit",root,"--draws",quiet=True)
    run("verify_second",root,"--draws",quiet=True)
    run("verify_direct","--results",root,"--after",quiet=True)
    run("verify_writer_cpu",root,"--write",quiet=True)
    check_text(root / "writer_cpu_check.json",RES / "writer_cpu_check.json")
    run("headlines", "--results", root)
    check_text(root / "headlines.json", RES / "headlines.json")
    tables = work / "tables"
    charts = work / "figures"
    for name in ("tables", "report_tables","decoder_tables","second_tables"):
        run(name, "--results", root, "--out", tables)
    run("build_demo", "--results", root, "--out", work / "review.html")
    run("figures", "--results", root, "--out", charts, "--charts-only")
    verify(root)
    expected = {p.relative_to(RES) for p in RES.rglob("*.csv") if p.name not in RAW}
    produced = {p.relative_to(root) for p in root.rglob("*.csv") if p.name not in RAW}
    if expected != produced:
        raise ValueError("CSV set mismatch " + repr(expected ^ produced))
    drift = sum(compare_csv(root / name, RES / name) for name in sorted(produced))
    for name in sorted(GENERATED):
        with gzip.open(root/name,"rb") as stream, gzip.open(RES/name,"rb") as ref:
            if stream.read()!=ref.read():
                raise ValueError(f"Changed transcript in {name}")
    print(f"Matched {len(GENERATED)} generated transcripts after decompression.")
    compare_transfer_ranks(root, RES)
    print(f"Checked {len(expected)} derived CSVs. Numeric fields differing within tolerance: {drift}.")
    names = {p.name for p in (PAPER / "tables").glob("*.tex")}
    if {p.name for p in tables.glob("*.tex")} != names:
        raise ValueError("Generated table list differs from the paper.")
    for name in sorted(names):
        check_text(tables / name, PAPER / "tables" / name)
    check_text(work / "review.html", HERE / "review.html")
    print(f"Exact text match for {len(names)} LaTeX tables and the offline explorer.")
    expected_charts = {"budget", "ordering", "matched", "search", "sweep", "queries", "opacity-map", "first-split",
                       "wall-time", "filter", "gap", "letters","shortlist","score-source",
                       "filter-clock","allowance","writer-rank","writer-shifts","reuse","two-fits","paper-word","weighting","components","live-calls","new-panel","panel-intervals"}
    if {p.stem for p in charts.glob("*.pdf")} != expected_charts:
        raise ValueError("Chart set mismatch")
    exact = 0
    for key in sorted(expected_charts):
        new, old = charts / (key + ".pdf"), PAPER / "figures" / (key + ".pdf")
        if not new.read_bytes().startswith(b"%PDF-") or new.stat().st_size < 1000:
            raise ValueError(f"Invalid PDF {key}")
        exact += new.read_bytes() == old.read_bytes()
    print(f"Regenerated {len(expected_charts)} charts, {exact} byte matches. Fonts and PDF backends can vary.")


def hashes():
    manifest = HERE / "workflow" / "SHA256SUMS"
    count = 0
    for line in manifest.read_text(encoding="utf8").splitlines():
        ref, name = line.split("  ", 1)
        target = (HERE / name).resolve()
        if HERE not in target.parents or hashlib.sha256(target.read_bytes()).hexdigest() != ref:
            raise ValueError("Digest mismatch in " + name)
        count += 1
    if not count:
        raise ValueError("Empty manifest")
    print("Verified", count, "file hashes.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("verify", "replay", "hashes"), nargs="?", default="verify")
    options = p.parse_args()
    start = time.perf_counter()
    if options.task == "verify":
        verify(RES)
    elif options.task == "hashes":
        hashes()
    else:
        if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
            raise RuntimeError("Run checks with assertions enabled.")
        subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-p", "test_*.py"],
                       cwd=HERE, check=True)
        with tempfile.TemporaryDirectory(prefix="print_to_pen_") as folder:
            replay(Path(folder))
    print("Completed %s in %.1f s." % (options.task, time.perf_counter() - start))


if __name__ == "__main__":
    main()

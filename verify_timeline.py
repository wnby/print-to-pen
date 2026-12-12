"""Audit the order of recorded artifacts in a full Git clone, without network access."""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
LIST = "results/vl_forecast.csv"
FROZEN = "1abdb28f666d1f1c4920303df94b01b3a1be0da039b0f7682e7b218447a7f81f"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def first(path):
    commits = git("log", "--diff-filter=A", "--format=%H", "--", path).splitlines()
    assert len(commits) == 1, path
    return commits[0].decode()


def clock(commit):
    t = git("show", "-s", "--format=%ct", commit).strip()
    return datetime.fromtimestamp(int(t), timezone.utc)


def unchanged(path, commit):
    old = git("show", commit + ":" + path)
    assert old == (ROOT / path).read_bytes(), path
    return old


def clock_records():
    """Verify the later timing protocol, exact implementation and twenty measured pools."""
    script = first("time_filter.py")
    design = first("workflow/filter_timing.md")
    ancestry = git("rev-list","--reverse","--first-parent","HEAD").decode().splitlines()
    assert ancestry.index(design) < ancestry.index(script)
    unchanged("workflow/filter_timing.md",design)
    unchanged("time_filter.py",script)
    logs = sorted((ROOT/"results/filter_time").glob("*/*/runs.csv"))
    assert len(logs) == 20
    starts = []
    for path in logs:
        file = path.relative_to(ROOT).as_posix()
        measured = first(file)
        assert ancestry.index(script) < ancestry.index(measured)
        raw = unchanged(file,measured)
        config = json.loads(unchanged(file.replace("runs.csv","config.json"),measured))
        for name, digest in config["program"].items():
            assert sha256(unchanged(name+".py",script)).hexdigest() == digest
        times = [datetime.fromisoformat(r["start_utc"]) for r in csv.DictReader(raw.decode().splitlines())]
        assert len(times)==26 and sorted(times)==times
        assert clock(script)<=times[0]<=times[-1]<=clock(measured)
        starts.extend(times)
    print("Filter clocks",design[:10],script[:10],len(logs),"logs",len(starts),"calls",
          min(starts).isoformat(),"to",max(starts).isoformat())
    return [p.relative_to(ROOT).as_posix() for p in logs]


def writer_records(stage="measure"):
    """Order of lists, acquisition and inference for the separate composite test."""
    phases={
        "plan":["workflow/writers.md"],
        "design":["writer_infer.py","writer_sources.py","writer_sources.json","writer_pixels.py",
                  "writer_policy.py","results/writer_members.csv","results/writer_scenes.csv"],
        "estimate":["writers.py","verify_writers.py","verify_writer_inputs.py","test_writers.py"],
        "cost":["workflow/reuse.md"],
        "comparison":["reuse.py","verify_reuse.py","test_reuse.py"],
        "figure":["workflow/writer_figure.md","word_rates.py","writer_strip.py","test_word_rates.py"],
        "issue":["results/writer_issue.json","results/writer_views.csv","results/writer_ranks.csv.gz"],
        "public":["workflow/writer_release.json","verify_list_release.py"],
        "ink":["results/writer_ink.json"],
        "measure":["results/writer_measure.json","results/writer_patches.csv",
                   "results/writer_composites.csv.gz","results/writer_hand.csv.gz"],
    }
    path=git("rev-list","--reverse","--first-parent","HEAD").decode().splitlines()
    previous=-1
    recorded=[]
    tags={}
    logs={}
    for key,files in phases.items():
        commit=first(files[0])
        assert path.index(commit)>previous
        for name in files:
            assert first(name)==commit
            content=unchanged(name,commit)
            if name.endswith(".json") and name.startswith("results/"):
                logs[key]=json.loads(content)
        recorded.extend(files)
        tags[key]=commit
        if key=="public":
            record=json.loads((ROOT/files[0]).read_bytes())
            assert record["commit"]==tags["issue"]
            date=datetime.fromisoformat(record["published_at"].replace("Z","+00:00"))
            assert clock(tags["issue"]) <= date <= clock(commit)
        if key=="ink":
            import verify_list_release
            verify_list_release.verify(record)
        if key in ("issue","ink","measure"):
            d=logs[key]
            low,high=map(datetime.fromisoformat,(d["start"],d["end"]))
            assert clock(path[previous])<=low<=high<=clock(commit)
            assert d["ranks_sha256"]==sha256(unchanged("results/writer_ranks.csv.gz",tags["issue"])).hexdigest()
            if key!="issue":
                assert d["issue_sha256"]==sha256(unchanged("results/writer_issue.json",tags["issue"])).hexdigest()
            if key=="measure":
                assert d["ink_sha256"]==sha256(unchanged("results/writer_ink.json",tags["ink"])).hexdigest()
                assert d["hand_sha256"]==sha256(unchanged("results/writer_hand.csv.gz",commit)).hexdigest()
            if key in ("issue","measure"):
                for file,digest in d["source_sha256"].items():
                    assert sha256(unchanged(file,tags["design"])).hexdigest()==digest
            print("Writer panel",key,low.isoformat(),high.isoformat(),"then",commit[:10])
        else:
            print("Writer panel",key,commit[:10],clock(commit).isoformat())
        previous=path.index(commit)
        if key==stage:
            break
    return recorded


def fit_records():
    """Check the exploratory decision was made during Box, before Fit inference."""
    original="results/writer_measure.json"
    phases={
        "plan":["workflow/fit.md"],
        "inputs":["fit_pixels.py","fit_infer.py","verify_fit_pixels.py","test_fit_pixels.py"],
        "statistics":["fit_summary.py","verify_fit.py","test_fit_summary.py"],
        "box":[original],
        "fit":["results/fit_measure.json","results/fit_hand.csv.gz","results/fit_patches.csv",
               "results/fit_composites.csv.gz"],
    }
    path=git("rev-list","--first-parent","--reverse","HEAD").decode().splitlines()
    times={}
    records={}
    previous=-1
    for key,files in phases.items():
        commit=first(files[0])
        assert path.index(commit)>previous
        previous=path.index(commit)
        times[key]=clock(commit)
        for name in files:
            assert first(name)==commit
            records[name]=unchanged(name,commit)
        print("Fit check",key,commit[:10],times[key].isoformat())
    box=json.loads(records[original])
    fit=json.loads(records["results/fit_measure.json"])
    ts=datetime.fromisoformat
    assert ts(box["start"]) < times["plan"] <= times["inputs"] <= times["statistics"] < ts(box["end"])
    assert ts(box["end"]) <= times["box"] <= ts(fit["start"]) < ts(fit["end"]) <= times["fit"]
    assert fit["primary_sha256"]==sha256(records[original]).hexdigest()
    for k in ("environment","design","ranks_sha256","ink_sha256"):
        assert box[k]==fit[k]
    source={**box["source_sha256"], **{name:sha256(records[name]).hexdigest()
             for name in ("fit_infer.py","fit_pixels.py","workflow/fit.md")}}
    assert fit["source_sha256"]==source
    for field,name in (("hand","hand.csv.gz"),("patches","patches.csv"),("composites","composites.csv.gz")):
        assert fit[field+"_sha256"]==sha256(records["results/fit_"+name]).hexdigest()
    assert box["runs"].keys()==fit["runs"].keys() and len(fit["runs"])==6
    for model,r in fit["runs"].items():
        assert r["margins"]==36864 and all(r[k]==box["runs"][model][k] for k in ("revision","text_sha256"))
        assert ts(fit["start"])<=ts(r["begin"])<=ts(r["end"])<=ts(fit["end"])
    print("Fit inference",fit["start"],"to",fit["end"])
    return [name for name in records if name!=original]


def weighting_records():
    """This diagnostic followed Box results and was logged while Fit ran."""
    plan=["workflow/weighting.md"]
    scripts=["weighting.py","verify_weighting.py","test_weighting.py"]
    outputs=["results/weight_counts.csv","results/weight_recall.csv","results/weight_budget.csv"]
    names=[["results/writer_summary.csv"],plan,scripts,["results/fit_measure.json"],
           ["results/fit_summary.csv"],outputs]
    path=git("rev-list","--first-parent","--reverse","HEAD").decode().splitlines()
    commits=[first(files[0]) for files in names]
    assert [path.index(c) for c in commits]==sorted(set(path.index(c) for c in commits))
    for files,c in zip(names,commits):
        for file in files:
            assert first(file)==c
            unchanged(file,c)
    record=json.loads(unchanged("results/fit_measure.json",commits[3]))
    ts=datetime.fromisoformat
    after,design,script,raw,analysis,output=map(clock,commits)
    assert ts(record["start"])<=after<=design<=script<ts(record["end"])<=raw<=analysis<=output
    print("Weighting, exploratory after Box",commits[0][:10],"plan",commits[1][:10],
          "code",commits[2][:10],"Fit results",commits[3][:10],"summary",commits[-1][:10])
    return plan+scripts+outputs


def writer_repeat_records():
    """This numerical repeat uses the model library on the same CPU host."""
    plan=["workflow/writer_cpu.md","writer_cpu.py","verify_writer_cpu.py","test_writer_cpu.py"]
    raw=["results/writer_cpu.json","results/writer_cpu.csv.gz"]
    protocol,commit=first(plan[0]),first(raw[0])
    for paths,when in ((plan,protocol),(raw,commit)):
        for k in paths:
            assert first(k)==when
            unchanged(k,when)
    record=json.loads(unchanged(raw[0],commit))
    box=json.loads((ROOT/"results/writer_measure.json").read_bytes())
    ts=datetime.fromisoformat
    assert ts(box["start"])<clock(protocol)<ts(box["end"])
    assert ts(box["end"])<=ts(record["start"])<ts(record["end"])<=clock(commit)
    assert sha256(unchanged(raw[1],commit)).hexdigest()==record["sha256"]
    for name,hexval in record["files"].items():
        assert sha256(unchanged(name,protocol)).hexdigest()==hexval
    print("CPU repeat",protocol[:10],record["start"],record["end"],"then",commit[:10])
    return plan+raw


def archive(output):
    """Save first Git observations. Include no author details or commit messages."""
    evidence = {}
    inventory = [
        "workflow/protocol.md", "workflow/bisection.md", "workflow/confirmation.md",
        "workflow/exact.md", "workflow/pilot_pair.md", "workflow/letters.md",
        "workflow/handoff.md", "workflow/smol.md", "workflow/order_stability.md",
        "workflow/score_source.md", "score_source.py", "order_stability.py",
        "workflow/prefixes.md", "prefix_infer.py", "results/prefix_calls.csv.gz", "results/prefix_calls.json",
        "vl_forecast.py", "vl_infer.py", "smol_infer.py", LIST,
        "results/scam.csv.gz", "results/rta.csv.gz", "results/grid_b32.csv.gz",
        "results/grid_rn50.csv.gz", "results/confirmation_live.csv",
        "results/letter_b32.csv.gz", "results/pilot_pair_draws.csv.gz",
    ]
    for model in ("vl", "smol"):
        for phase in ("screen", "remainder"):
            inventory.extend("results/" + model + "_" + phase + ext for ext in (".json", ".csv.gz"))
    inventory.extend(["workflow/filter_timing.md","time_filter.py",*clock_records()])
    inventory.extend(writer_records())
    inventory.extend(fit_records())
    inventory.extend(weighting_records())
    inventory.extend(writer_repeat_records())
    for name in inventory:
        sha = first(name)
        evidence[name] = {
            "first_commit": sha, "committer_utc": clock(sha).isoformat(),
            "file_sha256_at_first_commit": sha256(git("show", sha+":"+name)).hexdigest(),
        }
    buf = (json.dumps(evidence, sort_keys=True, indent=2)+"\n").encode("utf8")
    if output is not None:
        with output.open("xb") as f:
            f.write(buf)
    else:
        assert (ROOT / "workflow/timeline.json").read_bytes() == buf
    print("Matched", len(evidence), "first appearances in local Git history.")


def run(qwen_only, first_only):
    assert git("rev-parse", "--is-shallow-repository").strip() == b"false", "Full history required"
    lock = first(LIST)
    assert lock.startswith("59b6b6c")
    assert sha256(unchanged(LIST, lock)).hexdigest() == FROZEN
    for filename in ("vl_forecast.py", "workflow/handoff.md", "vl_inputs.json"):
        unchanged(filename, lock)
    ancestry = git("rev-list", "--reverse", "--first-parent", "HEAD").decode().splitlines()
    print("Lists", lock[:10], clock(lock).isoformat())
    for prefix, script in (("vl", "vl_infer.py"), ("smol", "smol_infer.py")):
        if prefix == "smol" and qwen_only:
            break
        before = first(script)
        assert ancestry.index(lock) < ancestry.index(before)
        if prefix == "smol":
            assert ancestry.index(first("results/vl_screen.csv.gz")) < ancestry.index(first("workflow/smol.md"))
            assert ancestry.index(first("workflow/smol.md")) <= ancestry.index(before)
        previous_digest = None
        for which, size in (("screen", 1732), ("remainder", 11240)):
            if which == "remainder" and first_only:
                break
            stem = "results/" + prefix + "_" + which
            blob = stem + ".csv.gz"
            record = stem + ".json"
            after = first(blob)
            assert after == first(record)
            assert ancestry.index(before) < ancestry.index(after)
            config = json.loads(unchanged(record, after))
            assert config["phase"] == which and config["forecast_sha256"] == FROZEN
            assert config["queries"] == size and config.get("screen_sha256") == previous_digest
            previous_digest = sha256(unchanged(blob, after)).hexdigest()
            assert config["output_sha256"] == previous_digest
            t0, t1 = [datetime.fromisoformat(config[k]) for k in ("start_utc", "end_utc")]
            assert clock(before) <= t0 <= t1 <= clock(after)
            if prefix == "smol" and which == "screen":
                study = first("workflow/score_source.md")
                measured = first("results/vl_remainder.csv.gz")
                assert ancestry.index(measured) < ancestry.index(study) < ancestry.index(after)
                assert t0 <= clock(study) <= t1
                unchanged("workflow/score_source.md", study)
                print("Score source diagnostic specified during the second screen", study[:10])
            for path, digest in config["sources"].items():
                # The one Windows/LF difference is recorded in workflow/line_endings.md.
                b = git("show", before + ":" + path)
                on_disk = (ROOT / path).read_bytes()
                if path == "inputs.json" and on_disk != b:
                    assert on_disk.replace(b"\r\n", b"\n") == b
                else:
                    assert on_disk == b, (path, before)
                assert sha256(on_disk).hexdigest() == digest, path
            print(prefix, which, t0.isoformat(), t1.isoformat(), "then", after[:10], clock(after).isoformat())
            before = after
    if not qwen_only and not first_only:
        followup = first("workflow/prefixes.md")
        script = first("prefix_infer.py")
        complete = first("results/smol_remainder.csv.gz")
        prefix = first("results/prefix_calls.csv.gz")
        check = ["results/smol_screen.csv.gz", "workflow/prefixes.md", "prefix_infer.py",
                 "results/smol_remainder.csv.gz", "results/prefix_calls.csv.gz"]
        indices = [ancestry.index(first(f)) for f in check]
        assert indices == sorted(set(indices))
        cfg = json.loads(unchanged("results/prefix_calls.json",prefix))
        assert first("results/prefix_calls.json") == prefix
        assert sha256(unchanged("results/prefix_calls.csv.gz",prefix)).hexdigest()==cfg["output_sha256"]
        for path,rev in (("prefix_infer.py",script),("workflow/prefixes.md",followup)):
            assert sha256(unchanged(path,rev)).hexdigest()==cfg["sources"][path]
        record=json.loads(unchanged("results/smol_remainder.json",complete))
        lo,hi=[datetime.fromisoformat(record[k]) for k in ("start_utc","end_utc")]
        t0,t1=[datetime.fromisoformat(cfg[k]) for k in ("start_utc","end_utc")]
        assert lo <= clock(followup) <= clock(script) <= hi <= t0 <= t1 <= clock(prefix)
        print("Greedy follow-up",followup[:10],"implemented",script[:10],"ran",t0.isoformat(),t1.isoformat())
    print("Git ancestry, local clocks and file identities agree. These are not trusted timestamps.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qwen-only", action="store_true")
    ap.add_argument("--screen-only", action="store_true")
    ap.add_argument("--archive", type=Path, help="Save the full history extract to a new path")
    ap.add_argument("--decoder-only", action="store_true", help="Check the complete decoder chronology only")
    ap.add_argument("--writer-stage",choices=["design","figure","issue","public","ink","measure"],help="Check the writer test through this step")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Enable assertions")
    if args.writer_stage:
        writer_records(args.writer_stage)
        raise SystemExit(0)
    run(args.qwen_only, args.screen_only)
    if not (args.qwen_only or args.screen_only or args.decoder_only):
        archive(args.archive)

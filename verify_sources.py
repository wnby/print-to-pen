"""Check input inventories without a download. Optionally verify the cache and Git history."""
import argparse
from collections import Counter
from hashlib import sha1, sha256
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent
INVENTORY = {
    "inputs": (48, 6179468572),
    "holdout_inputs": (9, 1613636253),
    "audit_inputs": (3, 2914177988),
    "timing_inputs": (7, 606827319),
    "confirmation_inputs": (1, 606154023),
    "vl_inputs": (11, 4429592647),
    "smol_inputs": (12, 4497435577),
}
DECODERS = {"vl_inputs", "smol_inputs"}
# Four scripts gained new options or logging after the primary run.
HISTORICAL = {"paired_data.py": "efe7cfc", "analyze.py": "76fb7e8",
              "bootstrap.py": "76fb7e8", "dense.py": "76fb7e8"}
PROMPT = "fb97d4c4fa0ff99285d5f5e5e52c175f0d2c042899ec116d22d95d91591014ae"


def check_historical(git):
    archived = json.loads((ROOT / "workflow/run_manifest.json").read_bytes())["sha256_lf_text"]
    assert len(archived) == 15 and HISTORICAL.keys() <= archived.keys()
    checked = 0
    for name, expected in archived.items():
        if name in HISTORICAL:
            if not git:
                continue
            buf = subprocess.check_output(
                ["git", "show", HISTORICAL[name] + ":" + name], cwd=ROOT)
        else:
            buf = (ROOT / name).read_bytes()
        assert sha256(buf.replace(b"\r\n", b"\n")).hexdigest() == expected, name
        checked += 1
    print("Matched", checked, "historical source hashes.",
          "Used four older Git blobs." if git else "Four older Git blobs require --history.")


def check_file(path, size, kind, expected):
    assert path.stat().st_size == size, path
    h = sha256() if kind == "sha256" else sha1()
    if kind == "git":
        h.update(("blob %d\0" % size).encode("ascii"))
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    assert h.hexdigest() == expected, path


def inputs(cache=None, weights=None):
    seen = set()
    destinations = set()
    kinds = Counter()
    count = total = 0
    for manifest, counts in INVENTORY.items():
        items = json.loads((ROOT / (manifest + ".json")).read_bytes())
        path = (weights or cache) if manifest in DECODERS else cache
        count1 = total1 = 0
        for key, source in items.items():
            rev, repo = source["revision"], source["repo"]
            assert re.fullmatch("[a-f0-9]{40}", rev) and repo
            for name, desc in source["files"].items():
                identity = repo, rev, name
                assert identity not in seen and (key, name) not in destinations
                seen.add(identity)
                destinations.add((key, name))
                n = desc["bytes"]
                assert type(n) is int and n > 0
                assert set(desc) in ({"bytes", "sha256"}, {"bytes", "git"})
                kind = "git" if "git" in desc else "sha256"
                assert re.fullmatch("[a-f0-9]{%d}" % (40 if kind == "git" else 64), desc[kind])
                kinds[kind] += 1
                count1 += 1
                total1 += n
                if path:
                    check_file(path / key / name, n, kind, desc[kind])
        assert (count1, total1) == counts, (manifest, count1, total1)
        count += count1
        total += total1
        if path:
            print(manifest, "verified", count1, "files,", total1, "bytes.", flush=True)
    assert (count, total) == (91, 20847292379) and kinds == {"git": 69, "sha256": 22}
    print(count, "unique files,", total, "bytes across seven manifests.")
    if cache:
        script = cache / "scam/main_vlm_openclip.py"
        check_file(script, script.stat().st_size, "sha256", PROMPT)
        print("All cache digests match, including the separate prompt source.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Read the complete local measurement cache")
    parser.add_argument("--weights", type=Path, help="Optional separate decoder cache")
    parser.add_argument("--history", action="store_true", help="Requires Git and the full commit history")
    args = parser.parse_args()
    if args.weights and not args.cache:
        parser.error("--weights needs --cache")
    if not __debug__:
        parser.error("Run the checks without Python optimization")
    check_historical(args.history)
    inputs(args.cache, args.weights)


if __name__ == "__main__":
    main()

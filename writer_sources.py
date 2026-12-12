"""Acquire two public archives or read them locally, with the ink fetched last.

The first phase needs only the Caltech release and CVL central-directory
metadata. No extraction to archive-supplied paths. All ranges are inclusive
at the HTTP layer, half-open internally. Local full ZIPs are also supported.
"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import http.client
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
import zlib


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "writer_sources.json").read_text(encoding="utf8"))
CAL, CVL = SPEC["caltech"], SPEC["cvl"]
WORDS = CVL["words"].split()
CLASSES = CAL["classes"].split()
LOCAL_ZIP = "cvl-database-1-1.zip"
DIRECTORY = "cvl-directory.bin"
SCENES = "writer_scenes.csv"
MEMBERS = "writer_members.csv"


def digest(x):
    return hashlib.sha256(x).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def require(condition, what):
    if not condition:
        raise ValueError(what)


def csv_bytes(items):
    stream = io.StringIO(newline="")
    w = csv.DictWriter(stream, fieldnames=list(items[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(items)
    return stream.getvalue().encode("utf8")


def request(url, start, stop, full_size, curl=False):
    """Read one exact public range. Retry transient errors and respect Retry-After."""
    full = (start, stop) == (0, full_size)
    if curl:
        args = ["curl","--silent","--show-error","--fail","--location","--retry","4",
                "--connect-timeout","30","--max-time","600","--max-filesize",str(stop-start)]
        if not full:
            args.extend(["--range", f"{start}-{stop-1}"])
        args.extend(["--write-out", "%{http_code}", url])
        reply = subprocess.run(args,check=True,stdout=subprocess.PIPE).stdout
        require(reply[-3:] == (b"200" if full else b"206") and len(reply)==stop-start+3,
                "cURL did not receive the requested range")
        return reply[:-3]
    headers = {"Accept-Encoding": "identity", "User-Agent": "Print-to-Pen/1.0 (academic data replication)"}
    if not full:
        headers["Range"] = f"bytes={start}-{stop-1}"
    for i in range(6):
        pause = 3 * 2**i
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=220) as response:
                if not full:
                    expected = f"bytes {start}-{stop-1}/{full_size}"
                    require(response.status == 206 and response.headers.get("Content-Range") == expected,
                            f"Archive server did not supply {expected}. Use a local full ZIP.")
                block = response.read(stop - start + 1)
                if len(block) != stop - start:
                    raise IOError(f"Expected {stop-start} bytes, received {len(block)}")
                return block
        except (urllib.error.URLError, OSError, http.client.IncompleteRead) as exc:
            if isinstance(exc, urllib.error.HTTPError):
                if exc.code not in (408, 425, 429, 500, 502, 503, 504):
                    raise
                retry = exc.headers.get("Retry-After", "")
                if retry.isdigit():
                    pause = max(pause, int(retry))
            if i == 5:
                raise
            print("Retry", start, str(exc), "after", pause, "s", flush=True)
            time.sleep(pause)


def validate_full(path, item):
    require(path.stat().st_size == item["size"], f"Check release size for {path.name}")
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            md5.update(b)
            sha.update(b)
    require(md5.hexdigest() == item["md5"], "Upstream MD5 mismatch")
    if "sha256" in item:
        require(sha.hexdigest() == item["sha256"], "Release SHA-256 mismatch")


def background_sources(cache, fetch, curl=False):
    cache.mkdir(parents=True, exist_ok=True)
    cal = cache / "caltech-101.zip"
    if fetch and not cal.exists():
        raw = request(CAL["url"], 0, CAL["size"], CAL["size"], curl)
        require(digest(raw) == CAL["sha256"], "Caltech release")
        cal.write_bytes(raw)
    meta = cache / DIRECTORY
    if not meta.exists():
        start, n = CVL["directory_start"], CVL["directory_bytes"]
        if (cache / LOCAL_ZIP).is_file():
            with (cache / LOCAL_ZIP).open("rb") as f:
                f.seek(start)
                raw = f.read(n)
        elif fetch:
            raw = request(CVL["url"], start, start+n, CVL["size"], curl)
        else:
            raise FileNotFoundError(meta)
        require(digest(raw) == CVL["directory_sha256"], "CVL central directory")
        meta.write_bytes(raw)


def backgrounds(cache):
    """Select files by a fixed digest before decoding any image."""
    cal = cache / "caltech-101.zip"
    validate_full(cal, CAL)
    groups = defaultdict(dict)
    with zipfile.ZipFile(cal) as z, z.open("caltech-101/101_ObjectCategories.tar.gz") as f:
        with tarfile.open(fileobj=f, mode="r|gz") as tar:
            for m in tar:
                parts = m.name.split("/")
                if len(parts) != 3 or parts[1] not in CLASSES or not m.name.endswith(".jpg"):
                    continue
                require(m.isfile() and parts[0] == "101_ObjectCategories" and m.size < 10**7,
                        "Unexpected Caltech member")
                require(m.name not in groups[parts[1]], "Repeated member name")
                groups[parts[1]][m.name] = tar.extractfile(m).read()
    scenes, images, used = [], {}, set()
    for category in CLASSES:
        obj = category.replace("_", " ") if category != "airplanes" else "airplane"
        candidates = groups[category]
        count = 0
        for name in sorted(candidates, key=lambda k: (digest((SPEC["scene_order_prefix"]+k).encode()), k)):
            image = candidates[name]
            sha = digest(image)
            if sha in used:
                continue
            used.add(sha)
            uid = f"cw_{len(scenes)+1:04d}"
            scenes.append(dict(uid=uid, object=obj, word=WORDS[count % 12],
                               replicate=1+count//12, member=name, sha256=sha))
            images[uid] = image
            count += 1
            if count == 36:
                break
        require(count == 36, f"Insufficient unique scenes for {category}")
    require(len(used) == 1152, "Unbalanced design")
    return scenes, images


def members(cache):
    """Read the pinned directory prefix. Retain complete numerical writer blocks only."""
    raw = (cache / DIRECTORY).read_bytes()
    require(digest(raw) == CVL["directory_sha256"], "CVL directory digest")
    central = struct.Struct("<4s6H3L5H2L")
    pattern = re.compile(r"cvl-database-1-1/testset/words/([0-9]{4})/\1-(\d+)-(\d+)-(\d+)-([a-zA-Z]+)\.tif")
    writers = defaultdict(lambda: defaultdict(list))
    begin, seen = 0, []
    while begin + central.size <= len(raw):
        r = central.unpack_from(raw, begin)
        require(r[0] == b"PK\x01\x02", "Central entry")
        begin += central.size
        stop = begin + sum(r[10:13])
        if stop > len(raw):
            break
        name = raw[begin:begin+r[10]].decode("ascii", "replace")
        begin = stop
        match = pattern.fullmatch(name)
        if not match:
            continue
        writer, text, line, token, word = match.groups()
        if not seen or seen[-1] != writer:
            seen.append(writer)
        if word not in WORDS:
            continue
        require(r[3:5] == (0, 8), "Unexpected ZIP flags or compression")
        index = tuple(map(int, (text, line, token)))
        item = dict(writer=writer, word=word, member=name, offset=r[-1],
                    length=30 + len(name) + r[8], packed=r[8], size=r[9], crc32=f"{r[7]:08x}")
        writers[writer][word].append((index, item))
    require(seen == sorted(set(seen)), "Directory writer order")
    chosen = [k for k in seen[:-1] if set(writers[k]) == set(WORDS)][:32]
    require(len(chosen) == 32, "Need 32 complete writers")
    return [min(writers[k][w], key=lambda pair: pair[0])[1] for k in chosen for w in WORDS]


def base(cache, out, write=False):
    """Prepare and verify identifiers without accessing stored handwriting."""
    scenes, images = backgrounds(cache)
    crops = members(cache)
    for filename, items in ((SCENES, scenes), (MEMBERS, crops)):
        raw = csv_bytes(items)
        path = out / filename
        if write and not path.exists():
            path.write_bytes(raw)
        require(path.read_bytes() == raw, f"Design mismatch for {filename}")
    return scenes, images, crops


def unpack_member(raw, row):
    """Validate the local header as well as the CRC pinned before retrieval."""
    local = struct.Struct("<4s5H3L2H")
    r = local.unpack_from(raw)
    require(r[0] == b"PK\x03\x04" and r[2:4] == (0, 8), "Local ZIP header")
    require(r[6:9] == (int(row["crc32"], 16), row["packed"], row["size"]), "Member identity")
    require(r[10] == 0 and raw[30:30+r[9]] == row["member"].encode(), "Member filename")
    packed = raw[30+r[9]:]
    require(len(packed) == row["packed"] and row["size"] < 2**21, "Member length")
    inflater = zlib.decompressobj(-15)
    image = inflater.decompress(packed, row["size"]+1)
    require(inflater.eof and not inflater.unused_data and len(image) == row["size"], "Member stream")
    require(zlib.crc32(image) == r[6], "Crop CRC")
    return image


def blocks(crops):
    """Coalesce nearby ranges, bounding each request at 3 MiB."""
    groups = []
    for row in sorted(crops, key=lambda x:x["offset"]):
        a, b = row["offset"], row["offset"] + row["length"]
        if not groups or a-groups[-1][1] > 850_000 or b-groups[-1][0] > 3 * 2**20:
            groups.append([a,b,[row]])
        else:
            groups[-1][1] = b
            groups[-1][2].append(row)
    return groups


def crop_bytes(cache, crops, fetch=False, curl=False):
    """Read verified individual word images, retaining no other CVL records."""
    here = cache / "crops"
    whole = cache / LOCAL_ZIP
    if whole.is_file() and not here.exists():
        validate_full(whole, CVL)
    here.mkdir(parents=True, exist_ok=True)
    parts, data = blocks(crops), {}
    for i,(start,stop,rows) in enumerate(parts):
        files = [here / Path(r["member"]).name for r in rows]
        if any(not p.is_file() for p in files):
            if whole.is_file():
                with whole.open("rb") as source:
                    source.seek(start)
                    chunk = source.read(stop-start)
            elif fetch:
                chunk = request(CVL["url"], start, stop, CVL["size"], curl)
            else:
                raise FileNotFoundError("Missing CVL crops. Use --fetch or place the CVL archive in the cache.")
            for row, path in zip(rows, files):
                a = row["offset"] - start
                image = unpack_member(chunk[a:a+row["length"]], row)
                if path.exists():
                    require(path.read_bytes() == image, "Inconsistent cached crop")
                else:
                    path.write_bytes(image)
            print(stamp(), "verified word ranges",i+1,"/",len(parts),flush=True)
        for row, path in zip(rows,files):
            raw = path.read_bytes()
            require(len(raw) == row["size"] and f"{zlib.crc32(raw):08x}" == row["crc32"], path.name)
            data[row["writer"],row["word"]] = raw
    require(len(data) == 384, "Missing or repeated word crop")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["sources", "ink"])
    p.add_argument("--cache", type=Path, default=Path("writer-cache"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--curl", action="store_true", help="Use the installed curl for downloads")
    args = p.parse_args()
    c, out = args.cache, args.results
    out.mkdir(parents=True, exist_ok=True)
    if args.phase == "sources":
        background_sources(c,args.fetch,args.curl)
        scenes, _, crops = base(c,out,write=True)
        print(len(scenes),"photographs",len(crops),"CVL member names",len(blocks(crops)),"byte ranges")
        return
    issued = out / "writer_ranks.csv.gz"
    issue_record = out / "writer_issue.json"
    require(digest(issued.read_bytes()) == json.loads(issue_record.read_text())["ranks_sha256"],
            "Ensure rankings are in place before acquiring words")
    start = stamp()
    _, _, crops = base(c,out)
    data = crop_bytes(c,crops,args.fetch,args.curl)
    record = dict(start=start, end=stamp(), ranks_sha256=digest(issued.read_bytes()),
                  issue_sha256=digest(issue_record.read_bytes()),
                  members_sha256=digest((out/MEMBERS).read_bytes()),
                  files=[dict(writer=w, word=t, sha256=digest(raw)) for (w,t),raw in data.items()])
    path = out / "writer_ink.json"
    if path.exists():
        prev = json.loads(path.read_text())
        for key in ("files","members_sha256","ranks_sha256","issue_sha256"):
            require(prev[key] == record[key], key)
    else:
        path.write_bytes((json.dumps(record,indent=2)+"\n").encode("ascii"))
    print("Validated",len(data),"word crops")


if __name__ == "__main__":
    main()

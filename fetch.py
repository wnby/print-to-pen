"""Download only the public files pinned in inputs.json. Verify every byte."""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

LOCK = json.loads(Path(__file__).with_name("inputs.json").read_bytes())


def valid(path, manifest):
    if not path.is_file() or path.stat().st_size != manifest["bytes"]:
        return False
    if "sha256" in manifest:
        digest, wanted = hashlib.sha256(), manifest["sha256"]
    else:
        digest = hashlib.sha1(f"blob {manifest['bytes']}\0".encode())
        wanted = manifest["git"]
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1024 ** 2), b""):
            digest.update(buf)
    return digest.hexdigest() == wanted


def download(job):
    key, file, local, endpoint = job
    item = LOCK[key]
    spec = item["files"][file]
    dest = local / key / file
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix + ".partial")
    if valid(dest, spec):
        return
    hub = Path(os.getenv("HF_HUB_CACHE", str(Path.home() / ".cache/huggingface/hub")))
    cached = hub / ("models--" + item["repo"].replace("/", "--")) / "snapshots" / item["revision"] / file
    if not dest.exists() and valid(cached, spec):
        try:
            os.link(cached.resolve(), dest)
            return
        except OSError:
            pass
    url = f"{endpoint}/{item['repo']}/resolve/{item['revision']}/{file}"
    for trial in range(6):
        try:
            if temp.exists() and temp.stat().st_size >= spec["bytes"]:
                temp.unlink()
            pos = temp.stat().st_size if temp.exists() else 0
            headers = {"User-Agent": "paired-typography/1.0"}
            if pos:
                headers["Range"] = f"bytes={pos}-"
            suffix = "" if not trial else f"?download=true&retry={int(time.time())}"
            req = urllib.request.Request(url + suffix, headers=headers)
            with urllib.request.urlopen(req, timeout=90) as response:
                if response.status == 206:
                    if not response.headers["Content-Range"].startswith(f"bytes {pos}-"):
                        raise ValueError("wrong byte range")
                elif response.status == 200:
                    pos = 0
                else:
                    raise ValueError("unexpected response")
                with temp.open("ab" if pos else "wb") as f:
                    for buf in iter(lambda: response.read(1024 ** 2), b""):
                        f.write(buf)
            if valid(temp, spec):
                temp.replace(dest)
                print("Verified", key, file, spec["bytes"], flush=True)
                return
            raise ValueError("length or digest mismatch")
        except (OSError, ValueError, EOFError) as ex:
            print("Retry", key, file, trial, type(ex).__name__, getattr(ex, "code", ""), flush=True)
            time.sleep(min(10, 1 + 2 * trial))
    raise RuntimeError(f"Could not verify {key}/{file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--only", nargs="+", choices=list(LOCK), default=list(LOCK))
    args = parser.parse_args()
    jobs = [(key, file, args.cache, args.endpoint.rstrip("/"))
            for key in args.only for file in LOCK[key]["files"]]
    with cf.ThreadPoolExecutor(args.jobs) as workers:
        list(workers.map(download, jobs))


if __name__ == "__main__":
    main()

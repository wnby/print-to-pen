"""Compare the second panel priorities with the archived public GitHub release record.

Without --online, only local metadata, contents and times are checked. Online
checking sends anonymous GET requests to the public GitHub API and asset URL.
This checks a public milestone. Earlier access to data cannot be ruled out.
"""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
SLUG = "wnby/print-to-pen"
API = "https://api.github.com/repos/" + SLUG
WEB = "https://github.com/" + SLUG
TAG = "second-lists-v1"
NAME = "second_ranks.csv.gz"
RELEASE = API + "/releases/tags/" + TAG
DOWNLOAD = WEB + "/releases/download/" + TAG + "/" + NAME


def stamp(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def read(url):
    assert url in (RELEASE, DOWNLOAD, API + "/git/ref/tags/" + TAG)
    req = Request(url, headers={"User-Agent":"print-to-pen-reproduction"})
    with urlopen(req, timeout=45) as f:
        assert f.status == 200
        return f.read()


def summary(r):
    """Keep public release fields, omitting account and client information."""
    assert r["tag_name"] == TAG and r["prerelease"] and not r["draft"]
    assert r["html_url"] == WEB + "/releases/tag/" + TAG
    asset, = r["assets"]
    assert asset["name"] == NAME and asset["browser_download_url"] == DOWNLOAD
    assert asset["state"] == "uploaded"
    return {
        "release_api": RELEASE, "release": r["html_url"], "release_id": r["id"],
        "tag": TAG, "commit": r["target_commitish"], "published_at": r["published_at"],
        "download": DOWNLOAD, "file": NAME, "asset_id": asset["id"],
        "asset_created_at": asset["created_at"], "bytes": asset["size"],
        "asset_digest": asset["digest"]
    }


def verify(record, online=False):
    out = ROOT / "results"
    assert record["tag"] == TAG and record["file"] == NAME
    assert record["release_api"] == RELEASE and record["download"] == DOWNLOAD
    assert record["release"] == WEB + "/releases/tag/" + TAG
    assert len(record["commit"]) == 40
    ranks = (out/NAME).read_bytes()
    issued = json.loads((out/"second_issue.json").read_bytes())
    ink = json.loads((out/"second_ink.json").read_bytes())
    sha = hashlib.sha256(ranks).hexdigest()
    assert sha == issued["ranks_sha256"] == ink["ranks_sha256"]
    assert record["asset_digest"] == "sha256:" + sha and record["bytes"] == len(ranks)
    assert stamp(issued["end"]) <= stamp(record["asset_created_at"]) <= stamp(record["published_at"])
    assert stamp(record["published_at"]) < stamp(ink["start_utc"])
    if online:
        assert summary(json.loads(read(RELEASE))) == record
        ref = json.loads(read(API + "/git/ref/tags/" + TAG))
        assert ref["object"]["type"] == "commit" and ref["object"]["sha"] == record["commit"]
        assert read(DOWNLOAD) == ranks
    print("Second panel lists", record["commit"][:10], record["published_at"], "rank bytes", len(ranks),
          "GitHub checked" if online else "stored record checked")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--online", action="store_true")
    if not __debug__:
        p.error("Enable assertions")
    args=p.parse_args()
    verify(json.loads((ROOT/"workflow/second_release.json").read_bytes()),args.online)

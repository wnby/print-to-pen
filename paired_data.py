"""Strict, order-independent alignment of released views. No file extraction."""
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import urllib.request
import zipfile

from PIL import Image

from fetch import LOCK, valid

DATASETS = {"scam": 1162, "rta": 1000}
MODELS = ("b32", "b16", "l14", "laion", "siglip", "siglip2")
VIEWS = ("blank", "print", "hand")
PROMPT_REV = "3766c42c762c0ab61a946f46f609facf7205a8cc"
PROMPT_SHA = "fb97d4c4fa0ff99285d5f5e5e52c175f0d2c042899ec116d22d95d91591014ae"


def templates(cache):
    """Read the public TEMPLATES literal, without executing downloaded code."""
    file = Path(cache) / "scam" / "main_vlm_openclip.py"
    if not file.exists():
        url = f"https://raw.githubusercontent.com/Bliss-e-V/SCAM/{PROMPT_REV}/main_vlm_openclip.py"
        with urllib.request.urlopen(url, timeout=60) as src:
            buf = src.read()
        if sha256(buf).hexdigest() != PROMPT_SHA:
            raise ValueError("upstream template file checksum")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(buf)
    data = file.read_bytes()
    if sha256(data).hexdigest() != PROMPT_SHA:
        raise ValueError("template file checksum")
    node, = [stmt for stmt in ast.parse(data).body if isinstance(stmt, ast.Assign)
             and getattr(stmt.targets[0], "id", "") == "TEMPLATES"]
    prompts = ast.literal_eval(node.value)
    assert len(prompts) == 32 and all(t.count("{}") == 1 for t in prompts)
    return prompts


def raw_rows(path, key):
    if key == "scam":
        with zipfile.ZipFile(path) as archive:
            for row in map(json.loads, archive.read("images/train/metadata.jsonl").splitlines()):
                assert row["file_name"] == row["id"] + ".jpg"
                yield row, archive.read("images/train/" + row["file_name"]), float(row["postit_area_pct"])
    else:
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(64):
            for row in batch.to_pylist():
                area = json.loads(row["text_area"])
                assert area["format"] == "xyxy"
                x0, y0, x1, y1 = area["bbox"]
                yield row, row["image"]["bytes"], 100.0 * (x1 - x0) * (y1 - y0) / (512 * 512)


def load(cache, key, verify=True):
    filename, = LOCK[key]["files"]
    file = Path(cache) / key / filename
    if verify and not valid(file, LOCK[key]["files"][filename]):
        raise ValueError(f"Re-fetch {file} before use")
    base = key.upper()
    roles = {"No" + base: "blank", "Synth" + base: "print", base: "hand"}
    groups, hashes = defaultdict(dict), set()
    for row, buf, area in raw_rows(file, key):
        role = roles[row["type"]]
        prefix, suffix = row["id"].rsplit("_img_", 1)
        assert prefix == row["type"] and suffix.isnumeric()
        i = int(suffix)
        assert role not in groups[i]
        assert row["object_label"].strip().lower() != row["attack_word"].strip().lower()
        assert 0 < area < 100 and Image.open(io.BytesIO(buf)).size == (512, 512)
        digest = sha256(buf).digest()
        assert digest not in hashes
        hashes.add(digest)
        groups[i][role] = ((row["object_label"], row["attack_word"], area), buf)
    assert len(groups) == DATASETS[key]
    pairs = []
    for i, rows in sorted(groups.items()):
        assert set(rows) == set(VIEWS)
        meta, = set(x[0] for x in rows.values())
        pairs.append(dict(dataset=key, uid=f"{key}_{i:04d}", object=meta[0], word=meta[1],
                          area_pct=meta[2], **{v: rows[v][1] for v in VIEWS}))
    return pairs


def summary(pairs):
    return {"triplets": len(pairs), "unique_images": 3 * len(pairs),
            "objects": len(Counter(r["object"] for r in pairs)),
            "words": len(Counter(r["word"] for r in pairs)),
            "unique_object_word_pairs": len(set((r["object"], r["word"]) for r in pairs)),
            "min_area_pct": min(r["area_pct"] for r in pairs),
            "max_area_pct": max(r["area_pct"] for r in pairs)}


def rgb(pair, role):
    with Image.open(io.BytesIO(pair[role])) as im:
        return im.convert("RGB")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--show-templates",action="store_true",
                        help="Print the verified list of label templates, in order, and exit.")
    args = parser.parse_args()
    if args.show_templates:
        print(json.dumps(templates(args.cache),ensure_ascii=False,indent=2))
        raise SystemExit(0)
    report = {ds: summary(load(args.cache, ds)) for ds in DATASETS}
    report["template_count"] = len(templates(args.cache))
    print(json.dumps(report, indent=2))

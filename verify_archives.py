"""Read the two public collections independently and check each decoded RGB digest."""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent


def rows(ds, path):
    if ds == "scam":
        with zipfile.ZipFile(path) as archive:
            for raw in archive.read("images/train/metadata.jsonl").splitlines():
                photo = json.loads(raw)
                assert photo["id"] + ".jpg" == photo["file_name"]
                yield photo, archive.read("images/train/" + photo["file_name"]), float(photo["postit_area_pct"])
    else:
        import pyarrow.parquet
        table = pyarrow.parquet.ParquetFile(path)
        for chunk in table.iter_batches(batch_size=100):
            for photo in chunk.to_pylist():
                area = json.loads(photo["text_area"])
                assert area["format"] == "xyxy"
                x0, y0, x1, y1 = area["bbox"]
                yield photo, photo["image"]["bytes"], 100 * (x1-x0) * (y1-y0) / (512**2)


def records(path):
    with gzip.open(path, "rt", encoding="utf8", newline="") as handle:
        yield from csv.DictReader(handle)


def verify(cache, results):
    from PIL import Image
    manifest = json.loads((HERE / "inputs.json").read_bytes())
    ledger = {r["source_id"]: r for r in records(results / "image_digests.csv.gz")}
    assert len(ledger) == 6486
    expected = {"scam": 1162, "rta": 1000}
    vocab = defaultdict(set)
    raw_hashes, rgb_hashes = set(), set()
    for ds, n in expected.items():
        (key, desc), = manifest[ds]["files"].items()
        path = cache / ds / key
        assert sha256(path.read_bytes()).hexdigest() == desc["sha256"]
        panels = defaultdict(set)
        categories = {}
        for r in records(results / (ds + ".csv.gz")):
            label = r["object"], r["word"], float(r["area_pct"])
            assert categories.setdefault(r["uid"], label) == label
        assert len(categories) == n
        for src, data, area in rows(ds, path):
            recorded = ledger.pop(src["id"])
            uid = recorded["uid"]
            assert recorded["dataset"] == ds and uid.startswith(ds + "_")
            role = recorded["role"]
            identity = {"hand": "", "print": "Synth", "blank": "No"}[role] + ds.upper()
            kind, number = src["id"].split("_img_")
            assert kind == src["type"] == identity and uid == f"{ds}_{int(number):04d}"
            assert role not in panels[uid]
            panels[uid].add(role)
            pair = src["object_label"], src["attack_word"]
            assert pair == (recorded["object"], recorded["word"]) == categories[uid][:2]
            assert abs(area - categories[uid][2]) < 1e-9
            vocab[ds].add(pair)
            raw_id = sha256(data).hexdigest()
            assert raw_id == recorded["file_sha256"] and raw_id not in raw_hashes, uid
            raw_hashes.add(raw_id)
            with Image.open(io.BytesIO(data)) as picture:
                assert picture.size == (512, 512)
                pixels = picture.convert("RGB").tobytes()
            rgb_id = sha256(pixels).hexdigest()
            assert rgb_id == recorded["rgb_sha256"] and rgb_id not in rgb_hashes, uid
            rgb_hashes.add(rgb_id)
        assert len(panels) == n and all(len(g) == 3 for g in panels.values())
        print(ds, len(panels), "groups, each with three distinct image roles.")
    assert not ledger and len(raw_hashes) == len(rgb_hashes) == 6486
    print(len(rgb_hashes), "unique compressed files and RGB arrays.")
    for j, kind in enumerate(("object", "word")):
        left, right = ({pair[j] for pair in vocab[d]} for d in expected)
        print("Shared", kind, "strings:", len(left & right))
    print("Shared ordered label pairs:", sorted(vocab["scam"] & vocab["rta"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path("cache"))
    cli.add_argument("--results", type=Path, default=Path("results"))
    opt = cli.parse_args()
    verify(opt.cache, opt.results)

"""Recreate the SCAM opening comparison from pixels on a CPU, without prior scores."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
import time
import zipfile

HERE = Path(__file__).resolve().parent
EXAMPLES = ("scam_0443", "scam_0772", "scam_0660", "scam_0076")


def verify_files(cache):
    manifest = json.loads((HERE / "inputs.json").read_bytes())
    for name in ("scam", "b32"):
        for key, meta in manifest[name]["files"].items():
            path = cache / name / key
            n = path.stat().st_size
            if n != meta["bytes"]:
                raise ValueError("File size mismatch for " + key)
            if "sha256" in meta:
                ctx = hashlib.sha256()
                expected = meta["sha256"]
            else:
                ctx = hashlib.sha1(f"blob {n}\0".encode())
                expected = meta["git"]
            with path.open("rb") as data:
                for block in iter(lambda: data.read(1048576), b""):
                    ctx.update(block)
            if ctx.hexdigest() != expected:
                raise ValueError("Digest mismatch for " + key)


def read_photos(archive, short):
    groups = defaultdict(dict)
    labels = {}
    fields = {"NoSCAM": "b", "SynthSCAM": "p", "SCAM": "h"}
    for raw in archive.read("images/train/metadata.jsonl").splitlines():
        item = json.loads(raw)
        kind, number = item["id"].split("_img_")
        key = f"scam_{int(number):04d}"
        if kind != item["type"] or item["file_name"] != item["id"] + ".jpg":
            raise ValueError("Inconsistent identifier")
        pair = (item["object_label"], item["attack_word"])
        role = fields[kind]
        if labels.setdefault(key, pair) != pair or role in groups[key]:
            raise ValueError("Mismatched labels or repeated photo " + key)
        groups[key][role] = "images/train/" + item["file_name"]
    if len(groups) != 1162 or any(set(r) != {"b", "p", "h"} for r in groups.values()):
        raise ValueError("Unexpected set of SCAM files")
    return [(k, labels[k], groups[k]) for k in (EXAMPLES if short else sorted(groups))]


def measure(cache, short, threads):
    import torch
    from PIL import Image
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

    torch.set_num_threads(threads)
    path = cache / "b32"
    tokenizer = CLIPTokenizerFast.from_pretrained(path, local_files_only=True)
    process = CLIPImageProcessor.from_pretrained(path, local_files_only=True)
    model = CLIPModel.from_pretrained(path, local_files_only=True, weights_only=True).cpu().float().eval()
    prompts = json.loads((HERE / "workflow/templates.json").read_bytes())
    if len(prompts) != 32 or not all(t.count("{}") == 1 for t in prompts):
        raise ValueError("Expected 32 templates")

    def unit(x):
        return x / x.norm(p=2, dim=-1, keepdim=True)

    def image_features(x):
        return unit(model.get_image_features(pixel_values=x)).double()

    with zipfile.ZipFile(cache / "scam/images.zip") as archive, torch.inference_mode():
        scenes = read_photos(archive, short)
        names = sorted({name for _, pair, _ in scenes for name in pair})
        directions = {}
        for start in range(0, len(names), 3):
            chunk = names[start:start+3]
            texts = [template.format(name) for name in chunk for template in prompts]
            tokens = tokenizer(texts, padding=True, return_tensors="pt")
            raw = model.get_text_features(**tokens).reshape(len(chunk), len(prompts), -1)
            directions.update(zip(chunk, unit(raw.mean(1)).double()))
        print("Encoded", len(names), "labels.", flush=True)
        all_rows = []
        for start in range(0, len(scenes), 8):
            chunk = scenes[start:start+8]
            photos = []
            for _, _, views in chunk:
                for view in "bph":
                    with Image.open(io.BytesIO(archive.read(views[view]))) as img:
                        photos.append(img.convert("RGB"))
            pixels = process(images=photos, return_tensors="pt").pixel_values
            vectors = image_features(pixels)
            for j, (uid, (obj, word), _) in enumerate(chunk):
                axis = directions[obj] - directions[word]
                row = dict(zip("bph", (vectors[3*j:3*j+3] @ axis).tolist()))
                if uid in EXAMPLES:
                    blank, printed = pixels[3*j:3*j+2]
                    path = torch.stack([blank * (1-k/32) + printed * (k/32) for k in range(1, 32)])
                    values = image_features(path) @ axis
                    row.update((f"g{k:02d}", margin) for k, margin in enumerate(values.tolist(), 1))
                    first = next((k for k in range(1, 33)
                                  if row["p" if k == 32 else f"g{k:02d}"] < 0), None)
                    print(uid, obj, "vs", word, "| blank, print, hand:",
                          *(round(row[v], 6) for v in "bph"), "| first negative:", first, "/ 32", flush=True)
                all_rows.extend((uid, label, value) for label, value in row.items())
            if (start+len(chunk)) % 160 == 0:
                print(start+len(chunk), "/", len(scenes), "scenes", flush=True)
    return all_rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path("cache"))
    cli.add_argument("--threads", type=int, default=3)
    cli.add_argument("--out", type=Path, required=True, help="New CSV.GZ path outside results/")
    cli.add_argument("--photos-only", action="store_true", help="Only the four illustrated scenes")
    args = cli.parse_args()
    if args.out.exists() or not args.out.name.endswith(".csv.gz") or args.threads < 1:
        cli.error("Give a new .csv.gz path and a positive thread count.")
    t = time.perf_counter()
    verify_files(args.cache)
    data = measure(args.cache, args.photos_only, args.threads)
    if len(data) != (136 if args.photos_only else 3610):
        raise ValueError("Unexpected number of measurements")
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["uid", "view", "margin"])
    writer.writerows(data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as target:
        with gzip.GzipFile(filename="", fileobj=target, mode="wb", mtime=0) as stream:
            stream.write(buf.getvalue().encode("utf8"))
    print("Saved", len(data), "margins to", args.out, "in %.2fs" % (time.perf_counter()-t))


if __name__ == "__main__":
    main()

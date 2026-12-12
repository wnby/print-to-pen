"""Score an offline opacity grid, independent of the budgeted decision replay.

Run after encode.py for the six main models. The three extra checkpoints have
their own pinned weights. The generated ledgers support all counterfactual
budgets without reusing any handwriting for selecting an opacity.
"""
import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import fetch
from encode import encode_labels, load_model
from paired_data import DATASETS, MODELS, load, rgb, templates
from project import write_rows

EXTRA = json.loads(Path(__file__).with_name("holdout_inputs.json").read_bytes())
OPENCLIP = {"rn50": ("RN50", True), "dc32": ("ViT-B-32", False)}


def prepare(args, key, labels, *, fresh_text=False):
    """Return a frozen encoder, tensor preprocessor and label matrix."""
    if key in EXTRA:
        fetch.LOCK.update(EXTRA)
        for file in EXTRA[key]["files"]:
            fetch.download((key, file, args.cache, args.endpoint))
    if key in OPENCLIP:
        import open_clip
        assert open_clip.__version__ == "2.30.0"
        name, quick = OPENCLIP[key]
        file = str(args.cache / key / "open_clip_model.safetensors")
        model, _, pre = open_clip.create_model_and_transforms(name, pretrained=file, force_quick_gelu=quick)
        model = model.eval().to(args.device)
        tok = open_clip.get_tokenizer(name)
        patterns = templates(args.cache)
        words = tok([s.format(label) for label in labels for s in patterns])
        features = torch.cat([model.encode_text(a.to(args.device)).cpu() for a in words.split(128)])
        vec = F.normalize(features.reshape(len(labels), len(patterns), -1).mean(1), dim=-1)
        return (lambda x: model.encode_image(x, normalize=True),
                lambda ims: torch.stack([pre(im) for im in ims]), vec.numpy())
    model, tok, pre = load_model(args.cache, key, args.device)
    if key in MODELS and not fresh_text:
        with np.load(args.cache / "embeddings" / f"scam_{key}.npz") as f:
            assert f["labels"].tolist() == labels
            vec = f["ensemble"]
    else:
        vec = encode_labels(model, tok, labels, templates(args.cache), key, args.device)["ensemble"]
    return (lambda x: F.normalize(model.get_image_features(pixel_values=x), dim=-1),
            lambda ims: pre(images=ims, return_tensors="pt").pixel_values, vec)


def project_views(images, diffs, encoder, batch):
    features = torch.cat([encoder(p) for p in images.flatten(0, 1).split(batch)], dim=0)
    features = features.cpu().numpy().astype(np.float64).reshape(*images.shape[:2], -1)
    assert np.isfinite(features).all()
    return np.einsum("nvd,nd->nv", features, diffs)


@torch.inference_mode()
def run(args, key, data, labels):
    print("Starting", key, flush=True)
    encoder, pre, vec = prepare(args, key, labels)
    label_id = {word: j for j, word in enumerate(labels)}
    vec = vec.astype(np.float64)
    rows = []
    for dataset, pairs in data.items():
        start = time.monotonic()
        obj = [label_id[r["object"]] for r in pairs]
        foil = [label_id[r["word"]] for r in pairs]
        diffs = vec[obj] - vec[foil]
        grid = np.empty((len(pairs), 33), dtype=np.float64)
        hand = np.empty(len(pairs), dtype=np.float64)
        if key in MODELS:
            with np.load(args.cache / "embeddings" / f"{dataset}_{key}.npz") as f:
                assert f["ids"].tolist() == [r["uid"] for r in pairs]
                assert f["labels"].tolist() == labels
                np.testing.assert_equal(f["ensemble"], vec)
                stored = np.einsum("nvd,nd->nv", f["views"].astype(np.float64), diffs)
            grid[:, [0, 32, 8, 16, 24]] = stored[:, [0, 1, 3, 4, 5]]
            hand[:] = stored[:, 2]
            columns = np.array([j for j in range(1, 32) if j % 8 != 0])
        else:
            columns = np.arange(33)
        t = torch.tensor(columns, dtype=torch.float32, device=args.device)[None, :, None, None, None] / 32
        for i in range(0, len(pairs), args.pairs):
            part = pairs[i:i + args.pairs]
            region = slice(i, i + len(part))
            images = pre([rgb(r, v) for r in part for v in ("blank", "print")]).to(args.device)
            blank, printed = images.reshape(len(part), 2, 3, 224, 224).unbind(1)
            x = (1. - t) * blank[:, None] + t * printed[:, None]
            grid[region, columns] = project_views(x, diffs[region], encoder, args.batch)
            if key in EXTRA:
                h = pre([rgb(r, "hand") for r in part]).to(args.device)
                hand[region] = project_views(h[:, None], diffs[region], encoder, args.batch)[:, 0]
            if i % (args.pairs * 32) == 0 or i + len(part) == len(pairs):
                print(key, dataset, i + len(part), "/", len(pairs), f"{time.monotonic()-start:.1f}s", flush=True)
        for row, h, vals in zip(pairs, hand, grid):
            out = {k: row[k] for k in ("dataset", "uid", "object", "word")}
            out.update(model=key, h=h, b=vals[0], p=vals[-1])
            out.update({f"g{j:02d}": v for j, v in enumerate(vals[1:-1], 1)})
            rows.append(out)
    path = args.out / ("grid_" + key + ".csv.gz")
    write_rows(rows, path)
    print("Saved", path.name, flush=True)


def main():
    names = list(MODELS) + list(EXTRA)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--only", nargs="+", choices=names, default=names)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--pairs", type=int, default=8)
    args = parser.parse_args()
    torch.manual_seed(1701)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    args.out.mkdir(exist_ok=True, parents=True)
    data = {ds: load(args.cache, ds) for ds in DATASETS}
    labels = sorted({r[k] for d in data.values() for r in d for k in ("object", "word")})
    for key in args.only:
        run(args, key, data, labels)
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

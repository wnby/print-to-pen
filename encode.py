"""Encode the three released images and three opacity probes in FP32.

Output features stay in the local cache. No handwritten features enter the
print or blank encoders. Project the features into public scores with project.py.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

from fetch import LOCK, valid
from paired_data import DATASETS, MODELS, VIEWS, load, rgb, templates


def load_model(cache, key, device):
    folder = cache / key
    for file, meta in LOCK[key]["files"].items():
        if not valid(folder / file, meta):
            raise ValueError("Run fetch.py before encoding " + key + "/" + file)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, use_fast=key != "siglip")
    proc = AutoImageProcessor.from_pretrained(folder, local_files_only=True, use_fast=False)
    model, info = AutoModel.from_pretrained(
        folder, local_files_only=True, torch_dtype=torch.float32, output_loading_info=True,
        weights_only=True)
    assert not info["missing_keys"] and not info["mismatched_keys"], info
    assert all(k.endswith("position_ids") for k in info["unexpected_keys"]), info
    model = model.eval().to(device)
    print(key, type(model).__name__, type(tok).__name__, type(proc).__name__,
          sum(x.numel() for x in model.parameters()), "parameters", flush=True)
    return model, tok, proc


def encode_labels(model, tok, labels, prompts, key, device):
    batch = 128
    texts = [t.format(label) for label in labels for t in prompts + ["a photo of a {}."]]
    maxlen = model.config.text_config.max_position_embeddings
    pad = "max_length" if key.startswith("siglip") else True
    pieces = []
    for start in range(0, len(texts), batch):
        part = texts[start:start + batch]
        if pad == "max_length":
            data = tok(part, padding=pad, max_length=maxlen, return_tensors="pt")
            assert data.input_ids.shape[1] == maxlen and set(data.keys()) == {"input_ids"}
        else:
            data = tok(part, padding=pad, return_tensors="pt")
            assert data.input_ids.shape[1] <= maxlen
        pieces.append(model.get_text_features(**data.to(device)).cpu())
    embeddings = torch.cat(pieces).reshape(len(labels), len(prompts) + 1, -1)
    assert torch.isfinite(embeddings).all()
    return dict(ensemble=F.normalize(embeddings[:, :-1].mean(1), dim=-1).numpy(),
                single=F.normalize(embeddings[:, -1], dim=-1).numpy())


def pixels(proc, pairs):
    imgs = [rgb(row, role) for row in pairs for role in VIEWS]
    arr = proc(images=imgs, return_tensors="pt").pixel_values
    assert arr.shape == (len(pairs) * 3, 3, 224, 224)
    return arr.reshape(len(pairs), 3, 3, 224, 224)


def encode_images(model, proc, pairs, batch, device):
    outputs = []
    start = time.monotonic()
    with ThreadPoolExecutor(2) as pool:
        futures = {}
        steps = list(range(0, len(pairs), batch))
        for i, offset in enumerate(steps):
            for j in range(i, min(len(steps), i + 3)):
                if j not in futures:
                    futures[j] = pool.submit(pixels, proc, pairs[steps[j]:steps[j]+batch])
            x = futures.pop(i).result().to(device)
            b, p, h = x.unbind(1)
            views = torch.stack([b, p, h] + [b * (1-t) + p * t for t in (.25, .50, .75)], dim=1)
            feats = [model.get_image_features(pixel_values=part) for part in views.flatten(0, 1).split(2*batch)]
            features = F.normalize(torch.cat(feats), dim=-1).reshape(len(b), 6, -1).cpu()
            assert torch.isfinite(features).all()
            outputs.append(features)
            if i % 25 == 0 or i + 1 == len(steps):
                print(f"{offset+len(b):4d}/{len(pairs)} triplets, {time.monotonic()-start:.1f}s", flush=True)
    return torch.cat(outputs).numpy()


@torch.inference_mode()
def run(args, key, datasets):
    print("Encoding", key, flush=True)
    model, tok, proc = load_model(args.cache, key, args.device)
    labels = sorted({p[k] for data in datasets.values() for p in data for k in ("object", "word")})
    prompts = templates(args.cache)
    vectors = encode_labels(model, tok, labels, prompts, key, args.device)
    print(f"Encoded {len(labels)} labels with {len(prompts)} + 1 prompts", flush=True)
    for name, pairs in datasets.items():
        out = args.cache / ("smoke" if args.smoke else "embeddings")
        out.mkdir(exist_ok=True, parents=True)
        views = encode_images(model, proc, pairs, args.batch, args.device)
        assert views.shape[-1] == vectors["ensemble"].shape[-1]
        np.savez(out / f"{name}_{key}.npz", ids=[r["uid"] for r in pairs], views=views,
                 labels=labels, model=key, revision=LOCK[key]["revision"], **vectors)
    if args.device.startswith("cuda"):
        print("Peak CUDA memory", torch.cuda.max_memory_allocated() // (1024 ** 2), "MiB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--batch", type=int, default=16, help="triplets per step")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--only", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--smoke", action="store_true", help="8 triplets per dataset in a separate cache")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(1701)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    datasets = {name: load(args.cache, name)[:8 if args.smoke else None] for name in DATASETS}
    for key in args.only:
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        run(args, key, datasets)
        gc.collect()


if __name__ == "__main__":
    main()

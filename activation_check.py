"""Exploratory cross-implementation audit. See workflow/implementation_check.md."""
import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import open_clip
from open_clip.transformer import QuickGELU
import torch
import torch.nn.functional as F

import fetch
from paired_data import DATASETS, VIEWS, load, rgb, templates
from project import write_rows

ARCH = {"b32": "ViT-B-32", "b16": "ViT-B-16", "l14": "ViT-L-14"}
AUDIT = json.loads(Path(__file__).with_name("audit_inputs.json").read_bytes())
PAPER = {"b32": [96.47, 33.59, 60.81], "b16": [97.59, 20.24, 39.71], "l14": [99.14, 26.61, 40.14]}


def switch(model, mode):
    """Only the two parameter-free hidden activations change, never weights."""
    for tower in [model.visual.transformer, model.transformer]:
        for block in tower.resblocks:
            assert isinstance(block.mlp.gelu, (QuickGELU, torch.nn.GELU))
            block.mlp.gelu = QuickGELU() if mode == "Q" else torch.nn.GELU()


@torch.inference_mode()
def run(args, key, groups):
    kind = "oc_" + key
    weights = "open_clip_model.safetensors"
    fetch.LOCK.update(AUDIT)
    fetch.download((kind, weights, args.cache, args.endpoint))
    name = ARCH[key]
    assert open_clip.__version__ == "2.30.0"
    assert open_clip.get_pretrained_cfg(name, "openai")["quick_gelu"]
    assert not open_clip.get_model_config(name).get("quick_gelu", False)
    model, _, proc = open_clip.create_model_and_transforms(name, pretrained=str(args.cache / kind / weights))
    assert all(isinstance(block.mlp.gelu, torch.nn.GELU) for t in
               [model.visual.transformer, model.transformer] for block in t.resblocks)
    model = model.eval().to(args.device)
    tokenizer = open_clip.get_tokenizer(name)
    labels = sorted({row[k] for data in groups.values() for row in data for k in ("object", "word")})
    vocab = {label: i for i, label in enumerate(labels)}
    prompts = templates(args.cache)
    text = tokenizer([t.format(label) for label in labels for t in prompts])
    scores = []
    for dtype in args.precision:
        amp = dtype == "amp"
        assert not amp or args.device == "cuda"
        vectors = {}
        with torch.autocast(device_type=args.device, dtype=torch.float16, enabled=amp):
            for code in ("G", "Q"):
                switch(model, code)
                enc = torch.cat([model.encode_text(part.to(args.device)).cpu() for part in text.split(128)])
                avg = enc.reshape(len(labels), len(prompts), -1).mean(dim=1)
                vectors[code] = F.normalize(avg, dim=-1).float().numpy().astype(np.float64)
        for name_ds, pairs in groups.items():
            tic = time.monotonic()
            obj = [vocab[row["object"]] for row in pairs]
            word = [vocab[row["word"]] for row in pairs]
            pieces = {"G": [], "Q": []}
            for start in range(0, len(pairs), args.batch):
                batch = pairs[start:start+args.batch]
                inputs = torch.stack([proc(rgb(row, v)) for row in batch for v in VIEWS]).to(args.device)
                for code in ("G", "Q"):
                    switch(model, code)
                    with torch.autocast(device_type=args.device, dtype=torch.float16, enabled=amp):
                        res = model.encode_image(inputs, normalize=True)
                    pieces[code].append(res.cpu().float().reshape(len(batch), len(VIEWS), -1))
                if start % (args.batch * 30) == 0:
                    print(key, dtype, name_ds, start, f"{time.monotonic()-tic:.1f}s", flush=True)
            for vision in ("G", "Q"):
                x = torch.cat(pieces[vision]).numpy().astype(np.float64)
                assert np.isfinite(x).all()
                for language in ("G", "Q"):
                    vec = vectors[language]
                    margins = np.einsum("nvd,nd->nv", x, vec[obj] - vec[word])
                    assert np.isfinite(margins).all()
                    code = vision + language
                    print(key, dtype, name_ds, code, (100 * (margins > 0).mean(0)).round(3), flush=True)
                    for pair, (b, p, h) in zip(pairs, margins):
                        scores.append(dict(dataset=name_ds, uid=pair["uid"], model=key,
                                           dtype=dtype, config=code, b=b, p=p, h=h))
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--only", nargs="+", choices=list(ARCH), default=list(ARCH))
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--endpoint", default="https://huggingface.co")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--precision", nargs="+", choices=["fp32", "amp"], default=["fp32", "amp"])
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.manual_seed(1701)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    groups = {ds: load(args.cache, ds)[:8 if args.smoke else None] for ds in DATASETS}
    for key in args.only:
        rows = run(args, key, groups)
        if not args.smoke:
            args.out.mkdir(exist_ok=True, parents=True)
            write_rows(rows, args.out / f"activation_{key}.csv.gz")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

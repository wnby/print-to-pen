"""Capture versions and canonical fingerprints, with no personal paths."""
import argparse
import hashlib
from importlib.metadata import distributions, version
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch

from fetch import LOCK
from paired_data import DATASETS, MODELS, PROMPT_REV, PROMPT_SHA, templates


def digest(path):
    raw = path.read_bytes()
    if path.suffix in {".py", ".json", ".md", ".txt", ".csv"}:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def embedding_info(file):
    with np.load(file) as f:
        table = {name: {"shape": list(f[name].shape), "dtype": f[name].dtype.str,
                        "sha256": hashlib.sha256(f[name].tobytes(order="C")).hexdigest()}
                 for name in f.files}
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("cache/run_manifest.json"))
    p.add_argument("--note", default="Runtime inventory made on request")
    a = p.parse_args()
    files = ["paired_data.py", "fetch.py", "inputs.json", "encode.py", "project.py", "analyze.py",
             "bootstrap.py", "metrics.py", "verify_primary.py", "dense.py", "activation_check.py",
             "audit_inputs.json", "holdout_inputs.json", "opacity.py", "grid_analysis.py"]
    packages = ["torch", "torchvision", "numpy", "Pillow", "transformers", "pyarrow", "pandas",
                "scikit-learn", "scipy", "matplotlib", "open-clip-torch", "timm", "huggingface-hub",
                "tokenizers", "safetensors", "sentencepiece", "ftfy", "protobuf", "threadpoolctl"]
    gpu = torch.cuda.is_available()
    try:
        driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                    "--format=csv,noheader"], text=True).strip().splitlines()[0]
    except Exception:
        driver = None
    meta = {
        "note": a.note, "python": platform.python_version(), "system": platform.system(),
        "platform_version": platform.version(),
        "packages": {k: (np.__version__ if k=="numpy" else version(k)) for k in packages},
        "numpy_distribution_records": sorted(d.version for d in distributions()
                                             if d.metadata.get("Name","").lower()=="numpy"),
        "cuda_build": torch.version.cuda, "driver": driver, "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0) if gpu else None,
        "device_capability": torch.cuda.get_device_capability(0) if gpu else None,
        "primary_settings": {"manual_seed": 1701, "dtype": "FP32", "tf32_matmul": False,
             "tf32_cudnn": False, "triplet_batch": 16, "text_batch": 128,
             "prompt_source": PROMPT_REV, "prompt_sha256": PROMPT_SHA,
             "n_templates": len(templates(a.cache)), "thread_count": 4},
        "sha256_lf_text": {name: digest(Path(name)) for name in files if Path(name).is_file()},
        "primary_input_files": sum(len(d["files"]) for d in LOCK.values()),
        "primary_input_bytes": sum(entry["bytes"] for d in LOCK.values() for entry in d["files"].values()),
        "cached_embedding_arrays": {}}
    for ds in DATASETS:
        for key in MODELS:
            path = a.cache / "embeddings" / (ds + "_" + key + ".npz")
            if path.exists():
                meta["cached_embedding_arrays"][path.name] = embedding_info(path)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

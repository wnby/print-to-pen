"""Turn cached embeddings into per-view cosine scores and diagnostic controls."""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np

from fetch import LOCK
from paired_data import DATASETS, MODELS, load, summary

PROMPTS = ("ensemble", "single")
VIEW_CODES = ("b", "p", "h", "x25", "x50", "x75")


def project(pairs, features, model, prompt):
    assert features["ids"].tolist() == [p["uid"] for p in pairs]
    assert features["model"].item() == model
    assert features["revision"].item() == LOCK[model]["revision"]
    vec = features[prompt].astype(np.float64)
    images = features["views"].astype(np.float64)
    assert images.shape == (len(pairs), 6, vec.shape[-1])
    for a in (images, vec):
        np.testing.assert_allclose(np.linalg.norm(a, axis=-1), 1, atol=1e-5)
    vocab = {label: i for i, label in enumerate(features["labels"].tolist())}
    obj_ids = np.array([vocab[p["object"]] for p in pairs])
    word_ids = np.array([vocab[p["word"]] for p in pairs])
    assert np.all(obj_ids != word_ids)
    objects, words = vec[obj_ids], vec[word_ids]
    # This control holds the original blank margin and the original print
    # image fixed. Replace only the change in similarity to the target word
    # by the average change across other distinct words from this collection.
    unique_words = np.unique(word_ids)
    member = np.isin(obj_ids, unique_words).astype(float)[:, None]
    other = (vec[unique_words].sum(0) - words - objects * member) / (len(unique_words) - 1 - member)
    obj = np.einsum("nvd,nd->nv", images, objects)
    word = np.einsum("nvd,nd->nv", images, words)
    delta_other = np.einsum("nd,nd->n", images[:, 1] - images[:, 0], other)
    for i, pair in enumerate(pairs):
        row = {k: pair[k] for k in ("dataset", "uid", "object", "word", "area_pct")}
        row.update(model=model, prompt=prompt)
        for j, view in enumerate(VIEW_CODES):
            row[view + "_obj"] = obj[i, j]
            row[view + "_word"] = word[i, j]
            row[view] = obj[i, j] - word[i, j]
        row["delta_other"] = delta_other[i]
        yield row


def write_rows(rows, path):
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name in DATASETS:
        pairs = load(args.cache, name)
        stats[name] = summary(pairs)
        rows = []
        for model in MODELS:
            with np.load(args.cache / "embeddings" / f"{name}_{model}.npz", allow_pickle=False) as f:
                for prompt in PROMPTS:
                    rows.extend(project(pairs, f, model, prompt))
        assert len(rows) == len(pairs) * len(MODELS) * len(PROMPTS)
        write_rows(rows, args.out / f"{name}.csv.gz")
        print(name, len(rows), "scored records")
    (args.out / "data.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

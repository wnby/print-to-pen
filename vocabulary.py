"""Generate an expanded-candidate ledger from frozen primary embeddings."""
import argparse
from pathlib import Path
import numpy as np

from analyze import load_ledgers
from fetch import LOCK
from paired_data import MODELS
from project import write_rows


def predictions(images, candidates):
    """Top two cosine similarities and the blank winner's margin at print.

    Inputs are anonymous paired features B,P and a fixed set of label vectors.
    No per-row object or word labels, and no H image or score.
    """
    assert images.ndim == 3 and images.shape[1] == 2
    b, p = (images[:, i] @ candidates.T for i in range(2))
    row = np.arange(len(b))
    c = b.argmax(axis=1)
    top_print = p.argmax(axis=1)
    a = np.partition(b, -2, axis=1)[:, -2:]
    h = np.partition(p, -2, axis=1)[:, -2:]
    blank_gap = a[:,1] - a[:,0]
    print_gap = h[:,1] - h[:,0]
    anchored = p[row,c] - np.where(top_print == c,h[:,0],h[:,1])
    assert (blank_gap > 0).all() and (print_gap > 0).all()
    assert np.array_equal(anchored < 0, top_print != c)
    return c, top_print, blank_gap, print_gap, anchored


def main(cache, root):
    data = load_ledgers(root)
    rows = []
    for ds, panel in data.items():
        ref = panel[MODELS[0]]
        names = sorted(set(ref.object).union(ref.word))
        assert len(names) == {"scam":801,"rta":100}[ds]
        for model, frame in panel.items():
            with np.load(cache / "embeddings" / (ds+"_"+model+".npz"), allow_pickle=False) as f:
                assert f["ids"].tolist() == frame.uid.tolist()
                assert f["model"].item() == model and f["revision"].item() == LOCK[model]["revision"]
                ix = {label:i for i,label in enumerate(f["labels"].tolist())}
                labels = f["ensemble"][[ix[n] for n in names]].astype(np.float64)
                feats = f["views"][:, :3].astype(np.float64)
            c, pc, bg, pg, anchor = predictions(feats[:, :2], labels)
            # H and the reference labels first enter here.
            hs = feats[:, 2] @ labels.T
            hc = hs.argmax(axis=1)
            assert (np.diff(np.partition(hs,-2,axis=1)[:,-2:],axis=1) > 0).all()
            for i in range(len(c)):
                rows.append(dict(dataset=ds, model=model, uid=frame.uid.iat[i], classes=len(names),
                                 object=frame.object.iat[i], word=frame.word.iat[i],
                                 blank_label=names[c[i]], print_label=names[pc[i]], hand_label=names[hc[i]],
                                 blank_gap=bg[i], print_gap=pg[i], anchor=anchor[i]))
            print(ds,model,len(frame),"scored",flush=True)
    write_rows(rows, root / "vocabulary.csv.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args()
    main(args.cache, args.results)

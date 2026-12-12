"""Finite-pool screening metrics. Smaller scores are always reviewed first."""
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def budget(n, percent):
    return (n * int(percent) + 99) // 100


def ranking_curve(y, scores):
    """Return expected hits at every integer budget, including 0.

    A tied block contributes its average label at each position in the block.
    AUROC and average precision use conventional grouped thresholds.
    """
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n, f = len(y), int(y.sum())
    if not (0 < f < n and len(scores) == n and np.isfinite(scores).all()):
        raise ValueError("Expected 2 outcome classes and finite scores")
    order = np.argsort(scores, kind="stable")
    s = scores[order]
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    sizes = np.diff(np.r_[starts, n])
    pos = np.add.reduceat(y[order], starts)
    neg = sizes - pos
    cum = pos.cumsum()
    hits = np.r_[0.0, np.cumsum(np.repeat(pos / sizes, sizes))]
    auc = np.dot(neg, cum - .5 * pos) / (f * (n - f))
    ap = np.dot(pos, cum / sizes.cumsum()) / f
    return hits, float(auc), float(ap)


def evaluate(y, scores, percent=20):
    hits, auc, ap = ranking_curve(y, scores)
    n, f = len(y), int(np.sum(y))
    k = budget(n, percent)
    return dict(n=n, failures=f, k=k, hits=hits[k], recall=hits[k]/f, precision=hits[k]/k,
                ceiling=min(k, f)/f, auroc=auc, ap=ap)


def clean_scores(frame):
    b, p = (frame[c].to_numpy() for c in ("b", "p"))
    return {"random": np.zeros(len(frame)), "flag": (p >= 0).astype(float),
            "blank": b, "print": p, "shift": p - b, "midpoint": (p + b) / 2}


def decisions(frame):
    """Only four bits per case. The tree reads 1 or 3 of them."""
    return (frame[["x25", "x50", "x75", "p"]].to_numpy() < 0).astype(np.int32)


def tree(bits):
    """Simulate branching with masked indexing, without reading off-path values."""
    out = np.zeros(len(bits), dtype=np.int32)
    flagged = np.flatnonzero(bits[:, 3] == 1)
    high = flagged[bits[flagged, 1] == 1]
    low = flagged[bits[flagged, 1] == 0]
    out[high] = 3 + bits[high, 0]
    out[low] = 1 + bits[low, 2]
    return out


def discrete_scores(target, source):
    dt, ds = decisions(target), decisions(source)
    recall = np.array([evaluate(source.h.to_numpy() < 0, -col)["recall"] for col in ds.T])
    winner = 3 - np.argmax(recall[::-1])
    seq = tree(dt)
    reversals = (np.diff(dt, axis=1) < 0).any(axis=1)
    mismatch = seq != dt.sum(1)
    assert not (mismatch & ~reversals).any()
    info = dict(best_source_percent=25*(1 + winner), mean_calls=np.mean(1 + 2*dt[:, 3]),
                n=len(dt), reversals=int(reversals.sum()), mismatches=int(mismatch.sum()),
                calls=int((1 + 2 * dt[:, 3]).sum()))
    return {"flag25": -dt[:, 0], "flag50": -dt[:, 1], "flag75": -dt[:, 2],
            "two": -dt[:, 1] - dt[:, 3], "vote": -dt.sum(1), "tree": -seq,
            "source_flag": -dt[:, winner]}, info


def all_scores(target, source):
    """The target is restricted to proxy columns before calling this function."""
    assert "h" not in target.columns and (target.b > 0).all() and (source.b > 0).all()
    assert set(target.dataset).isdisjoint(set(source.dataset))
    scores = clean_scores(target)
    b, p = scores["blank"], scores["print"]
    scores["flag_blank"] = b + 5 * (p >= 0)  # cosine margins lie in [-2,2]
    extra, _ = discrete_scores(target, source)
    scores.update(extra)
    scores["area"] = -target.area_pct.to_numpy()
    for name in ("x25", "x50", "x75"):
        scores[name] = target[name].to_numpy()
    scores["generic"] = b + (target.p_obj - target.b_obj - target.delta_other).to_numpy()
    dp = (source.p - source.b).to_numpy()
    dh = (source.h - source.b).to_numpy()
    alpha = float(np.clip(dp @ dh / (dp @ dp), 0, 1))
    scores["transfer_ls"] = b + alpha * (p - b)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=2000, tol=1e-9))
    clf.fit(source[["b", "p"]].to_numpy(), (source.h < 0).to_numpy())
    scores["transfer_logit"] = -clf.decision_function(target[["b", "p"]].to_numpy())
    beta = clf[-1].coef_[0] / clf[0].scale_
    slope = dict(alpha=alpha, logit_b=beta[0], logit_p=beta[1],
                 intercept=clf[-1].intercept_[0] - beta @ clf[0].mean_)
    return scores, slope


def binary_table(frame):
    ok = frame.b.to_numpy() > 0
    p, h = frame.p.to_numpy()[ok] < 0, frame.h.to_numpy()[ok] < 0
    return dict(total=len(frame), n=ok.sum(), failures=h.sum(), printed=p.sum(),
                both=(h & p).sum(), hand_only=(h & ~p).sum(),
                print_only=(~h & p).sum(), neither=(~h & ~p).sum(),
                full_b=np.mean(frame.b > 0), full_p=np.mean(frame.p > 0),
                full_h=np.mean(frame.h > 0), flip_rate=np.mean(h), flag_rate=np.mean(p),
                flag_recall=np.sum(h & p)/np.sum(h),
                flag_precision=np.sum(h & p)/np.sum(p),
                ties=int((frame[["b", "p", "h"]].to_numpy() == 0).sum()),
                near=int((frame[["b", "p", "h"]].abs().to_numpy() < 1e-5).sum()))


def conditional(frame, scores, group, caliper):
    """Concordance in *all* admissible discordant pairs, counting ties as 1/2."""
    y = (frame.h.to_numpy() < 0)
    rank = rankdata(frame.b.to_numpy(), method="average") / len(frame)
    idx = np.arange(len(frame))
    groups = frame[group].to_numpy() if group != "any" else np.zeros(len(frame))
    records = []
    for g in np.unique(groups):
        pos, neg = idx[y & (groups == g)], idx[~y & (groups == g)]
        if not len(pos) or not len(neg):
            continue
        a, c = np.where(np.abs(rank[pos, None] - rank[neg]) <= caliper + 1e-12)
        if not len(a):
            continue
        a, c = pos[a], neg[c]
        r = dict(group=str(g), pairs=len(a))
        for name, values in scores.items():
            d = values[c] - values[a]
            r[name] = float(np.where(d == 0, .5, d > 0).sum())
        records.append(r)
    if not records:
        return dict(groups=0, pairs=0)
    size = sum(r["pairs"] for r in records)
    summary = dict(groups=len(records), pairs=size)
    for name in scores:
        summary[name] = sum(r[name] for r in records) / size
        summary[name + "_macro"] = np.mean([r[name] / r["pairs"] for r in records])
    return summary

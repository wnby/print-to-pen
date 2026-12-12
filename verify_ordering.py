"""Independent checks of within-flag extremes, AUC and turnover. Standard library."""
from collections import defaultdict
import csv
import gzip
from itertools import accumulate, product
import math
from pathlib import Path
import sys


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def exhaustive():
    """Enumerate all status sequences and contiguous flag splits through size 10."""
    groups = 0
    for n in range(1, 11):
        for m in range(n+1):
            pools = defaultdict(list)
            for bits in product((0,1), repeat=n):
                pools[sum(bits[:m]), sum(bits)].append(list(accumulate(bits, initial=0)))
            for (j,f), seq in pools.items():
                groups += 1
                gap = 0
                for k, counts in enumerate(zip(*seq)):
                    x, y = min(k, m), max(0, k-m)
                    assert max(counts) == min(x,j) + min(y, f-j)
                    assert min(counts) == max(0,x-m+j) + max(0,y-(n-m)+(f-j))
                    assert math.isclose(sum(counts)/len(counts),
                                        x*j/max(1,m) + y*(f-j)/max(1,n-m))
                    gap += min(k,f)-max(counts)
                assert gap == (m-j)*(f-j)
    return groups


def close(a,b):
    assert abs(float(a)-float(b)) < 1e-9, (a,b)


def verify(root):
    rows = {(r["dataset"],r["model"]):r for r in read(root / "ordering.csv")}
    curves = {(r["dataset"],r["model"],int(r["percent"])):r
              for r in read(root / "ordering_curve.csv")}
    baseline = {(r["dataset"],r["model"],r["method"]):r for r in read(root / "ranking.csv")
                if r["prompt"]=="ensemble" and r["sample"]=="own"}
    assert len(rows)==12 and len(curves)==12*101
    total = 0
    for ds in ("scam", "rta"):
        by_model = defaultdict(list)
        seen = set()
        for r in read(root / (ds+".csv.gz")):
            assert r["dataset"] == ds and r["uid"]
            key = r["model"], r["prompt"], r["uid"]
            assert key not in seen
            seen.add(key)
            assert all(math.isfinite(float(r[q])) for q in ("b", "p", "h"))
            if r["prompt"]=="ensemble" and float(r["b"])>0:
                p = float(r["p"])
                by_model[r["model"]].append((p>=0, float(r["h"])<0, float(r["b"]), p, r["uid"]))
        assert len(by_model)==6
        for model, data in by_model.items():
            record = rows[ds,model]
            s = sorted(data, key=lambda r:(r[0],r[2]))
            p = sorted(data, key=lambda r:r[3])
            hi = sorted(data, key=lambda r:(r[0],not r[1]))
            lo = sorted(data, key=lambda r:(r[0],r[1]))
            opt = sorted(data, key=lambda r:not r[1])
            n = len(data)
            k = math.ceil(n/5)
            f = sum(r[1] for r in data)
            m = sum(not r[0] for r in data)
            j = sum(r[1] for r in data if not r[0])
            assert 0<m<n and 0<f<n and len(set(r[-1] for r in data))==n
            assert (s[k-1][0],s[k-1][2]) != (s[k][0],s[k][2]) and p[k-1][3]!=p[k][3]
            old = set(s[:k])
            new = set(p[:k])
            def counts(order):
                return list(accumulate((r[1] for r in order), initial=0))
            def auc(order):
                # Average of numbers of later successes over all failures,
                # with half credit for ties. Distinct ranks are checked below.
                pairs = sum(n-1-i for i,r in enumerate(order) if r[1]) - f*(f-1)//2
                return pairs / (f*(n-f))
            assert len(set((r[0],r[2]) for r in data))==len(set(r[3] for r in data))==n
            upper, lower, cap, tier, printed = map(counts,(hi,lo,opt,s,p))
            fair = list(accumulate((j/m if not r[0] else (f-j)/(n-m) for r in hi),initial=0))
            for pct in range(101):
                q = (pct*n+99)//100
                point = curves[ds,model,pct]
                assert int(point["k"]) == q
                for name, curve in zip(("lower","flag","tier","print","upper","ceiling"),
                                       (lower,fair,tier,printed,upper,cap)):
                    close(point[name],curve[q]/f)
            inv = sum(a-b for a,b in zip(cap,upper))
            assert inv == (m-j)*(f-j)
            close(auc(hi),1-inv/(f*(n-f)))
            for c,order in (("print",p),("flag_blank",s)):
                close(baseline[ds,model,c]["auroc"],auc(order))
                close(baseline[ds,model,c]["hits"], counts(order)[k])
            expected = dict(n=n, failures=f, printed=m, both=j, k=k, min_hits=lower[k],
                            max_hits=upper[k], cap_hits=cap[k], tier_hits=tier[k],
                            print_hits=printed[k], slots_changed=len(new-old),
                            found=sum(r[1] for r in new-old), lost=sum(r[1] for r in old-new),
                            gap_flags_pp=(cap[k]-upper[k])*100/f, gap_order_pp=(upper[k]-printed[k])*100/f,
                            forced_inversions=inv, max_auc=auc(hi), print_auc=auc(p), tier_auc=auc(s))
            assert set(expected)==set(record)-{"dataset","model"}
            for col, x in expected.items():
                close(record[col],x)
            total += n+1
    print(f"Block-order bounds verified on {exhaustive()} small count configurations. "
          f"Checked all {total} integer quotas for the gap identity and {len(curves)} curve rows.")


if __name__=="__main__":
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path("results"))

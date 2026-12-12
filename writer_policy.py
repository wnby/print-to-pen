"""Priority lists published before acquiring any CVL scans."""
from writer_sources import require


def assign(measures):
    """Give identical scores fractional inclusion, publishing first ranks as well."""
    keys = dict(blank=lambda r:r["b"], print=lambda r:r["p"],
                flag=lambda r:r["p"]>=0, tier=lambda r:(r["p"]>=0,r["b"]))
    pool = [r for r in measures if r["b"]>0]
    n = len(pool)
    k = (n+4)//5
    require(n>0,"Empty pool")
    for row in measures:
        row.update(eligible=int(row["b"]>0), n=n, k=k)
        for name in keys:
            row[name+"_rank"] = ""
            row[name+"_weight"] = 0.
    for name,fn in keys.items():
        ranked = sorted(pool,key=fn)
        i = 0
        while i<n:
            j=i+1
            while j<n and fn(ranked[j]) == fn(ranked[i]):
                j+=1
            mass = max(0,min(j-i,k-i))
            for row in ranked[i:j]:
                row[name+"_rank"],row[name+"_weight"] = i+1,mass/(j-i)
            i=j
        require(abs(sum(r[name+"_weight"] for r in measures)-k)<1e-8, "Issued quota")
    return measures

"""Reconstruct all letter-control recalls from saved scores and draw counts.

The default check uses only the Python standard library. With --pixels also
render the single upright strip and rebuild each permutation by a distinct
Pillow implementation. No scene images are needed in this second check.
"""
import argparse
import csv
import gzip
from hashlib import sha256
from pathlib import Path
from statistics import mean

ROLES=("upright","reverse","glyph","mirror")
NAMES=ROLES+("blank","print")
EFFECTS=("order","orientation","difference","interaction","reflection","paired","blank")


def read(root,name):
    p=root/(name+".csv")
    if not p.exists():
        p=p.with_suffix(".csv.gz")
    with (gzip.open if p.suffix==".gz" else open)(p,"rt",encoding="utf8",newline="") as stream:
        yield from csv.DictReader(stream)


def close(x,y):
    assert abs(float(x)-float(y))<1e-9, (x,y)


def pixels(r):
    from PIL import Image
    from letter_tiles import FONT_SHA256, patches
    assert r["font_sha256"]==FONT_SHA256
    bg=tuple(int(r[k]) for k in ("red","green","blue"))
    h=int(r["bottom"])-int(r["y"])
    w=int(r["cell"])
    word=r["word"]
    upright=patches(word,w,h,bg)[0]
    cut=[upright.crop((i*w,0,(i+1)*w,h)) for i in range(len(word))]
    for role in ROLES:
        img=Image.new("RGB",upright.size)
        for i,part in enumerate(cut):
            j=len(word)-1-i if role in ("reverse","mirror") else i
            if role in ("glyph","mirror"):
                part=part.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            img.paste(part,(j*w,0))
        assert img.histogram()==upright.histogram()
        assert sha256(img.tobytes()).hexdigest()==r[role+"_sha256"]


def layout(root,check_pixels):
    geom={r["uid"]:r for r in read(root,"patch_geometry")}
    result={}
    pal=[]
    for r in read(root,"letter_layout"):
        u=r["uid"]
        assert u not in result
        x,y,x1,y1=(int(geom[u][k]) for k in ("x0","y0","x1","y1"))
        w,gap=divmod(x1-x,len(r["word"]))
        x+=gap//2
        assert (x,y,x+w*len(r["word"]),y1,w)==tuple(int(r[k]) for k in ("x","y","right","bottom","cell"))
        assert int(r["white"])==(sum(int(r[k]) for k in ("red","green","blue"))<384)
        assert int(r["letters"])==len(r["word"])
        palindrome=r["word"]==r["word"][::-1]
        for a,b in [(0,1),(2,3)]:
            assert (r[ROLES[a]+"_sha256"]==r[ROLES[b]+"_sha256"])==palindrome
        if palindrome:
            pal.append((r["dataset"],r["word"]))
        if check_pixels:
            pixels(r)
        result[u]=r
    assert pal==[("rta","DVD")]*8 and geom.keys()==result.keys() and len(result)==2162
    return result


def effects(values):
    u,r,g,m,b,p=values
    return u-r,u-g,(u-r)-(u-g),(u-r)-(g-m),u-m,u-p,u-b


def ranks(rows):
    # The observed rankings are checked for uniqueness, including after
    # joining by scene. Cluster replication then only ties copies of one row.
    groups=[r[-1] for r in rows]
    y=[r[-1] for r in rows if r[-2]]
    rankings=[]
    for j in range(6):
        assert len({r[j] for r in rows})==len(rows)
        rankings.append([(r[-1],r[-2]) for r in sorted(rows,key=lambda v:v[j])])
    return groups,y,rankings


def resample(model,counts):
    idx,y,rankings=model
    quota=(sum(map(counts.__getitem__,idx))+4)//5
    total=sum(map(counts.__getitem__,y))
    out=[]
    for ranked in rankings:
        left=quota
        found=0
        for key,positive in ranked:
            add=counts[key]
            if add>=left:
                if positive:
                    found+=left
                break
            left-=add
            if positive:
                found+=add
        out.append(found/total)
    return out


def check(root,check_pixels):
    meta=layout(root,check_pixels)
    stats={(r["dataset"],r["model"],r["method"]):r for r in read(root,"letter_scores")}
    placebo={(r["dataset"],r["model"]):r for r in read(root,"letter_palindromes")}
    table={(r["dataset"],r["cluster"],r["model"],r["comparison"]):r
           for r in read(root,"letter_intervals")}
    assert (len(stats),len(placebo),len(table))==(72,12,196)
    models=sorted({m for _,m in placebo})
    assert len(models)==6
    grids={}
    for m in models:
        full=list(read(root,"letter_"+m))
        assert len(full)==2162 and set(r["uid"] for r in full)==meta.keys()
        for r in full:
            u=r["uid"]
            assert r["word"]==meta[u]["word"] and r["model"]==m and r["dataset"]==meta[u]["dataset"]
            grids[u,m]=r
    histories={}
    for ds in ("scam","rta"):
        raw=[r for r in read(root,ds) if r["prompt"]=="ensemble"]
        for group in ("word","object"):
            classes=sorted({r[group] for r in raw})
            index={s:j for j,s in enumerate(classes)}
            records={}
            for m in models:
                values,errors=[],[]
                for r in raw:
                    if r["model"]!=m:
                        continue
                    p=grids[r["uid"],m]
                    assert (p["object"],p["word"])==(r["object"],r["word"])
                    v=[float(p[k]) for k in ROLES]
                    if r["word"]=="DVD":
                        errors.extend((abs(v[0]-v[1]),abs(v[2]-v[3])))
                    if float(r["b"])>0:
                        values.append((*v,float(r["b"]),float(r["p"]),float(r["h"])<0,index[r[group]]))
                q=placebo[ds,m]
                assert int(q["compared"])==len(errors) and int(q["equal"])==errors.count(0.)
                if errors:
                    close(q["max_error"],max(errors))
                else:
                    assert q["max_error"]==""
                obj=ranks(values)
                for meth,result in zip(NAMES,resample(obj,[1]*len(classes))):
                    s=stats[ds,m,meth]
                    assert int(s["n"])==len(values) and int(s["failures"])==len(obj[1])
                    close(result,s["recall"])
                    close(result*len(obj[1]),s["hits"])
                records[m]=obj
            histories[ds,group]=len(classes),records
    vals={key:[] for key in table}
    seen=0
    a,b=read(root,"cluster_counts"),read(root,"letter_draws")
    for r,obs in zip(a,b):
        ds,group=r["dataset"],r["cluster"]
        assert all(r[k]==obs[k] for k in ("dataset","cluster","draw"))
        n,prep=histories[ds,group]
        weights=list(map(int,r["counts"].split()))
        assert n==sum(weights)==len(weights) and min(weights)>=0
        run={m:resample(prep[m],weights) for m in models}
        run["macro"]=[sum(v)/6 for v in zip(*run.values())]
        for name,z in zip(NAMES,run["macro"]):
            close(obs[name],z)
        for key,z in run.items():
            for name,x in zip(EFFECTS,effects(z)):
                bucket=vals[ds,group,key,name]
                assert int(r["draw"])==len(bucket)
                bucket.append(x)
        seen+=1
    assert seen==16000 and next(a,None) is None and next(b,None) is None
    for (ds,g,m,name),row in table.items():
        v=sorted(vals[ds,g,m,name])
        assert int(row["draws"])==len(v)==4000
        estimates=[mean(float(stats[ds,key,method]["recall"]) for key in
                        (models if m=="macro" else [m])) for method in NAMES]
        close(effects(estimates)[EFFECTS.index(name)],row["estimate"])
        close(v[99]*.025+v[100]*.975,row["low"])
        close(v[3899]*.975+v[3900]*.025,row["high"])
    print("Verified 2,162 layouts, 51,888 predictions by key, 72 recalls, 96 palindrome pairs, "
          "16,000 paired draws and 196 intervals." + (" Also checked all 8,648 RGB digests." if check_pixels else ""))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",nargs="?",default=Path("results"),type=Path)
    p.add_argument("--pixels",action="store_true")
    opts=p.parse_args()
    check(opts.root,opts.pixels)

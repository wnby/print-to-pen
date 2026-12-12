"""Reconstruct input, edit and generic-control provenance from the measurement cache.

No model inference. This retrospective check reads the two original archives,
processor files, SCAM prompt source and the primary panel's cached embeddings.
"""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import PIL
import card_pixels
import patch_views
from paired_data import DATASETS, MODELS, VIEWS, load, raw_rows, rgb, templates, PROMPT_REV, PROMPT_SHA
from project import write_rows, PROMPTS
from fetch import valid

HERE=Path(__file__).resolve().parent


def digest(raw):
    return sha256(raw).hexdigest()


def configs(cache, root):
    processors={}
    for stream in ("inputs","holdout_inputs","timing_inputs","confirmation_inputs","audit_inputs"):
        for key,meta in json.loads((HERE / (stream+".json")).read_text(encoding="utf8")).items():
            if key in DATASETS:
                continue
            item=processors[key]={"repo":meta["repo"],"revision":meta["revision"]}
            if "preprocessor_config.json" in meta["files"]:
                spec=cache/key/"preprocessor_config.json"
                assert valid(spec,meta["files"]["preprocessor_config.json"])
                raw=spec.read_bytes()
                item.update(loader="Transformers, slow image processor",settings=json.loads(raw))
            else:
                item.update(loader="OpenCLIP 2.30.0 validation transform",
                            script=("activation_check.py" if key.startswith("oc_")
                                    else "confirmation.py" if key=="conv" else "dense.py"))
    phrases=templates(cache)
    vals=dict(note="Reconstructed from the pinned inputs after measurement. "
                   "Templates are read from the verified public source with paired_data.templates.",
              processor_files=processors,
              template_revision=PROMPT_REV,template_file_sha256=PROMPT_SHA,
              ordered_template_sha256=[digest(s.encode()) for s in phrases],
              text_mean="Arithmetic mean of unnormalized template features, followed by L2 normalization.",
              image_features="L2-normalized, dot products for the primary ledger computed in float64.",
              edit_config=dict(Pillow=PIL.__version__,channels="RGB",side=512,
                font=card_pixels.FONT.name,font_sha256=digest(card_pixels.FONT.read_bytes()),
                card_box=card_pixels.BOX,card_max_point_size=48,ink_max_size=[236,70],
                patch_threshold_inclusive=12,padding=2,
                relocation="Reflect the rectangle through the image center without rotating its contents."))
    (root/"trace_inputs.json").write_bytes((json.dumps(vals,indent=2,ensure_ascii=False)+"\n").encode())


def photos(cache,root):
    """Record exact image bytes and decoded 512 x 512 RGB planes, including edits."""
    inputs,edited=[],[]
    checks={}
    with (root/"patch_geometry.csv").open(encoding="utf8",newline="") as stream:
        for r in csv.DictReader(stream):
            checks[r["uid"]]=r
    lock=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    for ds in DATASETS:
        print("Full image checks",ds,flush=True)
        pairs=load(cache,ds)
        archive,=lock[ds]["files"]
        keys={digest(raw):row["id"] for row,raw,_ in raw_rows(cache/ds/archive,ds)}
        assert len(keys)==3*len(pairs)
        for p in pairs:
            meta={k:p[k] for k in ("dataset","uid","object","word")}
            for role in VIEWS:
                h=digest(p[role])
                inputs.append(dict(**meta,role=role,source_id=keys[h],file_sha256=h,
                                   rgb_sha256=digest(rgb(p,role).tobytes())))
            blank=rgb(p,"blank")
            poses=patch_views.extract(blank,rgb(p,"print"))
            for name,x in poses[-1].items():
                assert str(x)==checks[p["uid"]][name]
            cards=card_pixels.render(blank,p["word"])
            _,size,hash_ink=card_pixels.glyphs(p["word"])
            patch=patch_views.render(blank,*poses[:3])
            hashes={name+"_sha256":digest(im.tobytes()) for name,im in
                    zip(card_pixels.ROLES+patch_views.ROLES,cards+patch)}
            assert len(hashes)==7
            edited.append(dict(dataset=ds,uid=p["uid"],font_size=size,ink_sha256=hash_ink,**hashes))
    write_rows(inputs,root/"image_digests.csv.gz")
    write_rows(edited,root/"edit_digests.csv.gz")


def words(cache,root):
    """Independent scalar reconstruction instead of the original mean text vector."""
    rows=[]
    worst=0.
    for ds in DATASETS:
        with gzip.open(root/(ds+".csv.gz"),"rt",encoding="utf8",newline="") as stream:
            score={(r["uid"],r["model"],r["prompt"]):r for r in csv.DictReader(stream)}
        vocab=sorted({r["word"] for r in score.values()})
        word_hash=digest(json.dumps(vocab,ensure_ascii=False,separators=(",",":")).encode("utf8"))
        for key in MODELS:
            with np.load(cache/"embeddings"/f"{ds}_{key}.npz",allow_pickle=False) as pack:
                ids=pack["ids"].tolist()
                positions={label:k for k,label in enumerate(pack["labels"].tolist())}
                views=pack["views"].astype(np.float64)
                delta=views[:,1]-views[:,0]
                for name in PROMPTS:
                    vectors=pack[name].astype(np.float64)
                    all_words=vectors[[positions[label] for label in vocab]]
                    changes=delta @ all_words.T
                    for i,uid in enumerate(ids):
                        r=score[uid,key,name]
                        total=float(changes[i].sum())
                        removed=float(r["p_word"])-float(r["b_word"])
                        extra=r["object"] in vocab
                        obj=float(r["p_obj"])-float(r["b_obj"]) if extra else 0.
                        count=len(vocab)-1-int(extra)
                        test=(total-removed-obj)/count
                        worst=max(worst,abs(test-float(r["delta_other"])))
                        rows.append(dict(dataset=ds,uid=uid,model=key,prompt=name,
                            vocab_sha256=word_hash,vocab_size=len(vocab),exclude_object=int(extra),
                            other_count=count,total_change=total,exclude_word_change=removed,
                            exclude_object_change=obj,reconstructed=test))
    assert worst<1e-12
    write_rows(rows,root/"word_sums.csv.gz")
    print(f"Checked {len(rows)} generic changes. Largest absolute error {worst:.3g}.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,default=Path("cache"))
    ap.add_argument("--results",type=Path,default=Path("results"))
    p=ap.parse_args()
    configs(p.cache,p.results)
    words(p.cache,p.results)
    photos(p.cache,p.results)

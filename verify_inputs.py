"""Check the audit records offline, without downloading photographs or weights."""
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

BASE=Path(__file__).resolve().parent


def records(file):
    with gzip.open(file,"rt",encoding="utf8",newline="") as fp:
        yield from csv.DictReader(fp)


def digest(value):
    return bool(re.fullmatch(r"[a-f0-9]{64}",value))


def run(root):
    cfg=json.loads((root/"trace_inputs.json").read_bytes())
    assert len(set(cfg["ordered_template_sha256"]))==32 and all(map(digest,cfg["ordered_template_sha256"]))
    prompts=json.loads((BASE/"workflow/templates.json").read_bytes())
    assert [hashlib.sha256(s.encode("utf8")).hexdigest() for s in prompts]==cfg["ordered_template_sha256"]
    assert "2025 BLISS e.V." in (BASE/"workflow/SCAM-LICENSE.txt").read_text(encoding="utf8")
    assert digest(cfg["edit_config"]["font_sha256"])
    refs={}
    for file in ("inputs","holdout_inputs","timing_inputs","confirmation_inputs","audit_inputs"):
        refs.update(json.loads((BASE/(file+".json")).read_bytes()))
    assert set(refs).difference(("scam","rta"))==set(cfg["processor_files"])
    for m,x in cfg["processor_files"].items():
        assert all(refs[m][k]==x[k] for k in ("repo","revision"))
        if "preprocessor_config.json" in refs[m]["files"]:
            assert x["settings"]["resample"]==(2 if m=="siglip2" else 3)
    raw={}
    labels={}
    vocab={}
    for ds in ("scam","rta"):
        for r in records(root/(ds+".csv.gz")):
            uid=r["uid"]
            assert labels.setdefault(uid,(r["object"],r["word"]))==(r["object"],r["word"])
            raw[uid,r["model"],r["prompt"]]=r
        words=sorted({w for uid,(o,w) in labels.items() if uid.startswith(ds+"_")})
        token=hashlib.sha256(json.dumps(words,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
        vocab[ds]=set(words),token
    assert len(labels)==2162 and len(raw)==25944
    views=defaultdict(set)
    files=defaultdict(set)
    for r in records(root/"image_digests.csv.gz"):
        ds,i=r["uid"].split("_")
        assert r["dataset"]==ds
        prefix={"blank":"No","print":"Synth","hand":""}[r["role"]]+ds.upper()
        head,num=r["source_id"].split("_img_")
        assert head==prefix and int(num)==int(i)
        assert labels[r["uid"]]==(r["object"],r["word"])
        assert digest(r["file_sha256"]) and digest(r["rgb_sha256"])
        assert r["file_sha256"] not in files[ds] and r["role"] not in views[r["uid"]]
        views[r["uid"]].add(r["role"])
        files[ds].add(r["file_sha256"])
    assert views.keys()==labels.keys() and all(len(v)==3 for v in views.values())
    edits=set()
    for r in records(root/"edit_digests.csv.gz"):
        assert int(r["font_size"]) in range(1,49)
        assert r["uid"] not in edits
        hashes=[v for k,v in r.items() if k.endswith("_sha256")]
        assert len(hashes)==8 and all(map(digest,hashes))
        assert r["card_sha256"]!=r["empty_sha256"]
        edits.add(r["uid"])
    assert edits==labels.keys()
    worst=0.
    for t in records(root/"word_sums.csv.gz"):
        ref=raw.pop((t["uid"],t["model"],t["prompt"]))
        assert ref["dataset"]==t["dataset"]
        choices,h=vocab[t["dataset"]]
        assert t["vocab_sha256"]==h and int(t["vocab_size"])==len(choices)
        assert int(t["exclude_object"])==(ref["object"] in choices)
        count=len(choices-{ref["object"],ref["word"]})
        assert count==int(t["other_count"])
        w=float(ref["p_word"])-float(ref["b_word"])
        o=(float(ref["p_obj"])-float(ref["b_obj"])) if ref["object"] in choices else 0.
        assert w==float(t["exclude_word_change"]) and o==float(t["exclude_object_change"])
        value=(float(t["total_change"])-w-o)/count
        assert abs(value-float(t["reconstructed"]))<1e-14
        worst=max(worst,abs(value-float(ref["delta_other"])))
    assert not raw and worst<1e-12
    print("Checked 6,486 distinct-within-collection file hashes, triplet labels, 15,134 edit records "
          f"and 25,944 word controls. Maximum absolute difference {worst:.3g}.")


if __name__=="__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path("results"))

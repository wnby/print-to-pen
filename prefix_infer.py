"""Complete unfinished two-choice prefixes under workflow/prefixes.md.

Qwen's first token always answers. SmolVLM batches with a non-answer are
replayed with both original option orders and then decoded greedily.
The original phase files are read only. No printed input is evaluated.
"""
import argparse
import csv
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
import time

from paired_data import load, rgb
from smol_fetch import CONFIG, verified
from smol_infer import components, source_hashes
from vl_forecast import checked, checksum, COLLECTIONS
from vl_infer import FORECAST, STAGES, dump, messages, stamp, write_gzip


PATTERN = re.compile(r"(?:Answer(?: is)?(?:\s*:\s*|\s+))?([AB])")
LIMIT = 6
SMOL = {330:" A", 389:" B", 49:"A", 50:"B"}
QWEN = {32:"A", 33:"B"}
LOGITS = ("logit_a", "logit_b", "bare_a", "bare_b")
FIELDS = ("dataset", "uid", "view", "object_slot", "image_sha256", "ids_sha256",
          "token_ids", "top_scores", "prefixes", "choice", "reason", *LOGITS)


def compact(xs):
    return json.dumps(xs, ensure_ascii=True, separators=(",", ":"))


def read_choice(text):
    match = PATTERN.fullmatch(text.strip())
    return match[1] if match else ""


def original(root, model):
    out = {}
    for phase in STAGES:
        stem = model + "_" + phase
        meta = json.loads((root/(stem+".json")).read_bytes())
        path = root/(stem+".csv.gz")
        assert meta["forecast_sha256"] == FORECAST and meta["output_sha256"] == checksum(path)
        with gzip.open(path, "rt", encoding="utf8", newline="") as f:
            for r in csv.DictReader(f):
                assert r["phase"] == phase
                if r["view"] == "print":
                    continue
                assert r["view"] in ("blank","hand")
                key = r["uid"],r["view"],r["object_slot"]
                assert key not in out
                out[key] = r
    assert len(out) == 4*sum(COLLECTIONS.values())
    return out


def worklist(root):
    order = checked(root)
    assert checksum(root/"vl_forecast.csv") == FORECAST
    qwen, smol = [original(root,m) for m in ("vl","smol")]
    assert set(qwen)==set(smol)
    assert all(int(r["top_id"]) in QWEN for r in qwen.values())
    work = []
    for scene in order:
        for view in ("blank", "hand"):
            pair = [smol[scene["uid"],view,a] for a in ("A","B")]
            if any(int(r["top_id"]) not in SMOL for r in pair):
                work.append((scene,view,pair))
    return work


def token_sequences(model, processor, slots, item, view, pair):
    """Reuse key/value states within one image only. Batch rows never mix."""
    import torch
    labels = item["object"], item["word"]
    texts = [processor.apply_chat_template(messages(*v),add_generation_prompt=True,tokenize=False)
             for v in (labels,labels[::-1])]
    picture = rgb(item,view)
    batch = processor(text=texts,images=[picture,picture],return_tensors="pt",padding=True)
    assert tuple(batch.pixel_values.shape)==(2,5,3,384,384) and batch.pixel_attention_mask.all()
    for i,(text,r) in enumerate(zip(texts,pair)):
        row = batch.input_ids[i][batch.attention_mask[i].bool()].tolist()
        assert len(row)==int(r["tokens"]) and row.count(model.config.image_token_id)==405
        assert sha256(compact(row).encode()).hexdigest()==r["ids_sha256"]
        assert sha256(item[view]).hexdigest()==r["image_sha256"]
        assert sha256(text.encode()).hexdigest()==r["text_sha256"]
        assert r["dataset"]==item["dataset"] and r["uid"]==item["uid"]
    eos=processor.tokenizer.eos_token_id
    assert eos==49154
    states=[dict(token_ids=[],top_scores=[],prefixes=[],choice="",reason="") for _ in pair]
    with torch.inference_mode():
        feed=batch.to(next(model.parameters()).device)
        mask=feed["attention_mask"]
        for step in range(LIMIT):
            y=model(**feed,use_cache=True,return_dict=True)
            final=y.logits[:,-1].float()
            if not torch.isfinite(final).all():
                raise ValueError("Nonfinite final logits")
            top,ids=final.max(dim=1)
            new_ids=ids.tolist()
            top_scores=top.tolist()
            if step==0:
                observed=final[:,list(slots)].tolist()
                for i,r in enumerate(pair):
                    if new_ids[i]!=int(r["top_id"]):
                        raise ValueError("Prefill winner changed",item["uid"],view,i,r["top_id"],new_ids[i])
                    states[i].update(dict(zip(LOGITS,observed[i])))
            for i,s in enumerate(states):
                if s["reason"]:
                    new_ids[i]=eos
                    continue
                s["token_ids"].append(new_ids[i])
                s["top_scores"].append(top_scores[i])
                text=processor.tokenizer.decode(s["token_ids"],skip_special_tokens=False,
                                                clean_up_tokenization_spaces=False)
                s["prefixes"].append(text)
                s["choice"]=read_choice(text)
                if s["choice"]:
                    s["reason"]="choice"
                elif new_ids[i]==eos:
                    s["reason"]="eos"
                elif step+1==LIMIT:
                    s["reason"]="limit"
            if all(s["reason"] for s in states):
                break
            past=y.past_key_values
            assert past.get_seq_length()==mask.shape[-1]
            mask=torch.cat([mask,torch.ones_like(mask[:,:1])],dim=1)
            feed={"input_ids":torch.tensor(new_ids,device=mask.device,dtype=torch.long)[:,None],
                  "attention_mask":mask,"past_key_values":past}
            del y
    for s,r in zip(states,pair):
        row={k:r[k] for k in FIELDS[:6]}
        row.update({k:compact(v) if isinstance(v,list) else v for k,v in s.items()})
        yield row


def run(args):
    import torch
    import transformers
    from transformers import Idefics3ForConditionalGeneration
    start=stamp()
    root=args.results
    target=root/"prefix_calls.csv.gz"
    cfg=root/"prefix_calls.json"
    tmp=root/".prefix_calls.incomplete"
    if any(f.exists() for f in (target,cfg,tmp)):
        raise FileExistsError("Use a fresh run folder. Keep existing transcripts.")
    work=worklist(root)
    assert work
    folder=verified(args.weights)
    processor,slots=components(folder)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This replication uses bfloat16 CUDA")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model,info=Idefics3ForConditionalGeneration.from_pretrained(
        folder,local_files_only=True,torch_dtype=torch.bfloat16,output_loading_info=True)
    assert not any(info.values())
    model=model.eval().to("cuda")
    cases={r["uid"]:r for d in COLLECTIONS for r in load(args.cache,d)}
    assert len(cases)==sum(COLLECTIONS.values())
    print(len(work),"image batches to replay. Only blank and hand.",flush=True)
    base=Path(__file__).resolve().parent
    hashes={k:checksum(base/k) for k in ("prefix_infer.py","workflow/prefixes.md")}
    raw={f"{m}_{s}.csv.gz":checksum(root/f"{m}_{s}.csv.gz") for m in ("vl","smol") for s in STAGES}
    meta=dict(start_utc=start,repo=CONFIG["repo"],revision=CONFIG["revision"],
              forecast_sha256=FORECAST,sources={**source_hashes(),**hashes},raw_sha256=raw,
              python=platform.python_version(),transformers=transformers.__version__,
              torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),
              attention=model.config._attn_implementation,precision="bfloat16",use_cache=True,
              limit=LIMIT,recognizer=PATTERN.pattern,eos=processor.tokenizer.eos_token_id,
              image_batches=len(work),prompts_rechecked=2*len(work))
    elapsed=time.monotonic()
    changes=extended=new_tokens=unresolved=0
    largest=0.
    with tmp.open("x",newline="",encoding="utf8") as handle:
        w=csv.DictWriter(handle,fieldnames=FIELDS,lineterminator="\n")
        w.writeheader()
        for n,(scene,view,pair) in enumerate(work,1):
            item=cases[scene["uid"]]
            assert all(item[k]==scene[k] for k in ("dataset","word","object"))
            for r,old in zip(token_sequences(model,processor,slots,item,view,pair),pair):
                w.writerow(r)
                difference=max(abs(r[k]-float(old[k])) for k in LOGITS)
                difference=max(difference,abs(json.loads(r["top_scores"])[0]-float(old["top_logit"])))
                changes+=int(difference>0)
                largest=max(largest,difference)
                count=len(json.loads(r["token_ids"]))
                extended+=int(count>1)
                new_tokens+=count-1
                unresolved+=int(r["choice"]=="")
            if n==1 or n%50==0 or n==len(work):
                handle.flush()
                os.fsync(handle.fileno())
                print(n,"/",len(work),"batches",round(time.monotonic()-elapsed,1),"s",flush=True)
    write_gzip(tmp,target)
    meta.update(end_utc=stamp(),same_winners=2*len(work),first_score_changes=changes,
                max_abs_first_score_change=largest,prompts_extended=extended,
                added_tokens=new_tokens,unresolved=unresolved,output_sha256=checksum(target))
    dump(cfg,meta)
    tmp.unlink()
    print("Saved",target.name,meta["output_sha256"],"changed prompts",changes,
          "unresolved",unresolved,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,default=Path("cache"))
    ap.add_argument("--weights",type=Path,default=Path("cache"))
    ap.add_argument("--results",type=Path,default=Path("results"))
    args=ap.parse_args()
    if not __debug__:
        ap.error("Enable assertions")
    run(args)

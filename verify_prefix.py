"""Reconstruct the prefix decisions, event counts and draws without analysis code."""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha1,sha256
import json
import math
from pathlib import Path

from verify_clusters import resamples, quantile
from verify_stability import match
from verify_vl import digest, read, ranks, ROOT, FILE_HASH, QUOTA


RAW = {"vl":{32:"A",33:"B"},"smol":{330:" A",389:" B",49:"A",50:"B"}}
RULES = ("b","p","h","hand_flags","print_flags")


def interpret(text):
    # Independent string operations, including rejection of missing separators.
    t=text.strip()
    for label in ("A","B"):
        if t==label:
            return label
        if t.endswith(label):
            stub=t[:-1]
            if not stub:
                continue
            token=stub.rstrip()
            if token.endswith(":"):
                token=token[:-1].rstrip()
            elif len(token)==len(stub):
                continue
            if token in ("Answer","Answer is"):
                return label
    return ""


def tokenizer(weights):
    from tokenizers import Tokenizer
    expected=json.loads((ROOT/"smol_inputs.json").read_bytes())["smolvlm"]["files"]["tokenizer.json"]
    path=weights/"smolvlm"/"tokenizer.json"
    b=path.read_bytes()
    assert len(b)==expected["bytes"]
    if "sha256" in expected:
        assert sha256(b).hexdigest()==expected["sha256"]
    else:
        assert sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==expected["git"]
    tok=Tokenizer.from_file(str(path))
    for i,s in {**RAW["smol"],19842:" Answer"}.items():
        assert tok.decode([i],skip_special_tokens=False)==s
    return tok


def keyed(rows, fields, total=None):
    out={tuple(r[k] for k in fields):r for r in rows}
    assert len(rows)==len(out)
    if total is not None:
        assert len(rows)==total
    return out


def inputs(root,m):
    rows=[]
    for phase in ("screen","remainder"):
        f=root/(m+"_"+phase+".csv.gz")
        assert digest(f)==json.loads((root/(m+"_"+phase+".json")).read_bytes())["output_sha256"]
        rows.extend(row for row in read(f) if row["view"] in ("blank","hand"))
    return keyed(rows,("uid","view","object_slot"),8648)


def verify_calls(root,records,weights):
    cfg=json.loads((root/"prefix_calls.json").read_bytes())
    assert cfg["forecast_sha256"]==FILE_HASH
    assert cfg["limit"]==6 and cfg["eos"]==49154
    assert cfg["revision"]==json.loads((ROOT/"smol_inputs.json").read_bytes())["smolvlm"]["revision"]
    assert set(cfg["raw_sha256"])=={m+"_"+s+".csv.gz" for m in RAW for s in ("screen","remainder")}
    for f,h in cfg["raw_sha256"].items():
        assert h==digest(root/f)
    assert {"prefix_infer.py","workflow/prefixes.md","smol_infer.py"}<=set(cfg["sources"])
    for f,h in cfg["sources"].items():
        assert h==digest(ROOT/f),f
    end=json.loads((root/"smol_remainder.json").read_bytes())["end_utc"]
    assert datetime.fromisoformat(end)<=datetime.fromisoformat(cfg["start_utc"])<=datetime.fromisoformat(cfg["end_utc"])
    path=root/"prefix_calls.csv.gz"
    assert digest(path)==cfg["output_sha256"]
    rows=keyed(read(path),("uid","view","object_slot"),cfg["prompts_rechecked"])
    replay={k[:2] for k,r in records.items() if int(r["top_id"]) not in RAW["smol"]}
    assert set(rows)=={(u,v,a) for u,v in replay for a in ("A","B")}
    assert len(replay)==cfg["image_batches"] and cfg["same_winners"]==len(rows)
    tok=tokenizer(weights) if weights else None
    changed=extended=added=missed=0
    maximum=0.
    for key,r in rows.items():
        raw=records[key]
        assert all(r[k]==raw[k] for k in ("dataset","image_sha256","ids_sha256"))
        ids,texts,vals=(json.loads(r[col]) for col in ("token_ids","prefixes","top_scores"))
        assert len(ids)==len(texts)==len(vals) and 1<=len(ids)<=6
        assert all(isinstance(v,int) and v>=0 for v in ids) and all(map(math.isfinite,vals))
        assert ids[0]==int(raw["top_id"])
        if ids[0] in RAW["smol"]:
            assert texts==[RAW["smol"][ids[0]]]
        if tok:
            for j,s in enumerate(texts,1):
                assert tok.decode(ids[:j],skip_special_tokens=False)==s,(ids,j,s)
        for j,txt in enumerate(texts[:-1]):
            assert not interpret(txt) and ids[j]!=49154
        choice=interpret(texts[-1])
        assert choice==r["choice"] and r["reason"]==(
            "choice" if choice else "eos" if ids[-1]==49154 else "limit")
        assert r["reason"]!="limit" or len(ids)==6
        errors=[abs(vals[0]-float(raw["top_logit"]))]
        for col in ("logit_a","logit_b","bare_a","bare_b"):
            assert float(r[col])<=vals[0]
            errors.append(abs(float(raw[col])-float(r[col])))
        changed+=int(max(errors)>0)
        maximum=max(maximum,*errors)
        extended+=int(len(ids)>1)
        added+=len(ids)-1
        missed+=int(not choice)
    match(cfg,first_score_changes=changed,max_abs_first_score_change=maximum,
          prompts_extended=extended,added_tokens=added,unresolved=missed)
    print("Verified",len(rows),"repeated first decisions and",added,"new tokens.",
          "All retained strings match the pinned tokenizer." if tok else "Tokenizer verification optional.")
    return rows


def verify(root,out,models,weights):
    cases=ranks(root)
    def table(name,fields,total=None):
        suffix=".csv.gz" if name in ("outcomes","draws") else ".csv"
        return keyed(read(out/("prefix_"+name+suffix)),["model","dataset",*fields],total)
    size=2*len(models)
    outcomes=table("outcomes",("uid","view","slot"),len(models)*8648)
    scores=table("scores",("slot",),size*3)
    choices=table("choices",("view",),size*2)
    lengths=table("lengths",("view","first_id","length"))
    ci=table("intervals",("cluster",),size*2)
    draws=table("draws",("cluster","draw"),size*8000)
    for m in models:
        raw=inputs(root,m)
        more=verify_calls(root,raw,weights) if m=="smol" else {}
        for ds,(n,k) in QUOTA.items():
            pool=sorted(uid for uid,r in cases.items() if r["dataset"]==ds)
            assert len(pool)==n
            forced={s:set(pool) for s in "AB"}
            failed={s:set(pool) for s in "AB"}
            possible={s:set(pool) for s in "AB"}
            for view in ("blank","hand"):
                flags=Counter()
                times=Counter()
                for uid in pool:
                    for slot in "AB":
                        key=uid,view,slot
                        r=raw[key]
                        want=slot if view=="blank" else ("B" if slot=="A" else "A")
                        top=int(r["top_id"])
                        if key in more:
                            text=json.loads(more[key]["prefixes"])
                            answer=interpret(text[-1])
                            num=len(text)
                        else:
                            answer=RAW[m][top].strip()
                            num=1
                        margin=float(r["logit_a"])-float(r["logit_b"])
                        f="A" if margin>0 else "B" if margin<0 else ""
                        result=outcomes.pop((m,ds,*key))
                        assert result["forced"]==f and result["choice"]==answer
                        match(result,first_id=top,length=num,replayed=int(key in more))
                        flags["first_choice"]+=int(num==1 and bool(answer))
                        flags["extended"]+=int(num>1)
                        flags["replayed"]+=int(key in more)
                        flags["ties"]+=int(not f)
                        flags["resolved_ties"]+=int(not f and bool(answer))
                        flags["changed_nonties"]+=int(bool(f) and bool(answer) and answer!=f)
                        flags["unresolved_ties"]+=int(not f and not answer)
                        flags["unresolved_nonties"]+=int(bool(f) and not answer)
                        times[top,num]+=1
                        if f!=want:
                            forced[slot].discard(uid)
                        if answer!=want:
                            failed[slot].discard(uid)
                            if answer:
                                possible[slot].discard(uid)
                match(choices[m,ds,view],n=2*n,**flags)
                for (top,num),count in times.items():
                    match(lengths.pop((m,ds,view,str(top),str(num))),count=count)
            for bank in (forced,failed,possible):
                bank["strict"]=bank["A"]&bank["B"]
            def rank(u,rule):
                return int(cases[u][rule]),cases[u]["tie"]
            for slot,fail in failed.items():
                row=scores[m,ds,slot]
                assert fail<=possible[slot]
                f=len(fail)
                old=forced[slot]
                match(row,n=n,k=k,failures=f,forced=len(old),possible=len(possible[slot]),
                      gained=len(fail-old),lost=len(old-fail),uniform=k/n if f else None)
                for rule in RULES:
                    selected=set(sorted(pool,key=lambda u:rank(u,rule))[:k])
                    a=len(selected&fail)
                    match(row,**{"hits_"+rule:a,"recall_"+rule:a/f if f else None})
            y=failed["strict"]
            both=scores[m,ds,"strict"]
            gap=(int(both["hits_p"])-int(both["hits_b"]))/len(y) if y else None
            ranks_by_rule={r:[rank(u,r) for u in pool] for r in ("p","b")}
            for group in ("word","object"):
                labels=[cases[u][group] for u in pool]
                diffs=[]
                samples=resamples(root,ds,group,labels,labels,[u in y for u in pool],ranks_by_rule)
                for i,(count,cut,total,rec) in enumerate(samples):
                    p,b=[round(rec[r]*total) if total else 0 for r in ("p","b")]
                    delta=(p-b)/total if total else None
                    if total:
                        diffs.append(delta)
                    match(draws.pop((m,ds,group,str(i))),n=count,k=cut,failures=total,
                          hits_p=p,hits_b=b,delta=delta)
                match(ci[m,ds,group],estimate=gap,valid=len(diffs),undefined=4000-len(diffs),
                      low=quantile(diffs,.025) if diffs else None,high=quantile(diffs,.975) if diffs else None)
            print(m,ds,"strict pairs",len(y),"upper bound",len(possible["strict"]),flush=True)
    assert not outcomes and not lengths and not draws
    print("Verified",len(scores),"ranking rows,",len(ci),"intervals and",8000*size,"paired draws.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results",type=Path,nargs="?",default=Path("results"))
    ap.add_argument("--summary",type=Path)
    ap.add_argument("--tokens",type=Path,help="Directory with pinned smolvlm subdirectory")
    ap.add_argument("--qwen-only",action="store_true")
    args=ap.parse_args()
    if not __debug__:
        ap.error("Enable assertions")
    verify(args.results,args.summary or args.results,("vl",) if args.qwen_only else ("vl","smol"),args.tokens)

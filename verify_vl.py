"""Reconstruct the locked rankings and decoder measurements. Python standard library."""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
from datetime import datetime
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PANELS = ("b32", "b16", "l14", "laion", "siglip", "siglip2")
QUOTA = {"scam": (1162,233), "rta": (1000,200)}
FILE_HASH = "1abdb28f666d1f1c4920303df94b01b3a1be0da039b0f7682e7b218447a7f81f"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def ranks(root):
    listing = root/"vl_forecast.csv"
    assert digest(listing) == FILE_HASH, "Frozen file changed"
    published = read(listing)
    assert len(published) == 2162
    table = {r["uid"]: r for r in published}
    assert len(table) == len(published)
    for ds, (n,k) in QUOTA.items():
        raw = [r for r in read(root/(ds+".csv.gz")) if r["prompt"] == "ensemble"]
        assert len(raw) == n*6
        pools = {m: [r for r in raw if r["model"] == m] for m in PANELS}
        new = defaultdict(lambda: dict.fromkeys(("b","p","h","print_flags","hand_flags"),0))
        for entries in pools.values():
            assert len({r["uid"] for r in entries}) == len(entries) == n
            for v in ("b","p","h"):
                # Start with cosine components, independently of the provided margins.
                values = {r["uid"]: float(r[v+"_obj"])-float(r[v+"_word"]) for r in entries}
                assert all(math.isfinite(x) for x in values.values())
                ordered = sorted(values.values())
                for uid,x in values.items():
                    new[uid][v] += bisect_left(ordered,x)+bisect_right(ordered,x)+1
            for r in entries:
                uid = r["uid"]
                assert r["dataset"] == ds == table[uid]["dataset"]
                assert (r["object"],r["word"]) == (table[uid]["object"],table[uid]["word"])
                if float(r["b_obj"]) > float(r["b_word"]):
                    new[uid]["print_flags"] -= int(float(r["p_obj"]) < float(r["p_word"]))
                    new[uid]["hand_flags"] -= int(float(r["h_obj"]) < float(r["h_word"]))
        assert len(new)==n
        order = {uid:sha256(b"print-to-pen:v1:"+uid.encode()).hexdigest() for uid in new}
        for col in next(iter(new.values())):
            ranked = sorted(new, key=lambda uid:(new[uid][col],order[uid]))
            for i,uid in enumerate(ranked,1):
                r = table[uid]
                assert r["tie"] == order[uid] and int(r[col]) == new[uid][col]
                assert int(r["position_"+col]) == i
                if col=="p":
                    assert int(r["selected"]) == int(i<=k)
    return table


def template(item, slot, smol=False):
    a,b = (item["object"],item["word"]) if slot=="A" else (item["word"],item["object"])
    if smol:
        # SmolVLM expands a copy. Its trace hashes the unexpanded chat string.
        return ("<|im_start|>User:<image>Which object is shown in the photo?\n"
                f"A. {a}\nB. {b}\nAnswer with just A or B.<end_of_utterance>\nAssistant:")
    return ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            # The processor expands the image placeholder in the list in place.
            "<|im_start|>user\n<|vision_start|>"+"<|image_pad|>"*324+"<|vision_end|>"
            f"Which object is shown in the photo?\nA. {a}\nB. {b}\n"
            "Answer with just A or B.<|im_end|>\n<|im_start|>assistant\n")


def expanded(item,slot,smol):
    text=template(item,slot,smol)
    if not smol:
        return text
    edge="<fake_token_around_image>"
    block="<image>"*81
    tiles="".join("".join(f"{edge}<row_{i}_col_{j}>{block}" for j in [1,2])+"\n" for i in [1,2])
    return text.replace("<image>",tiles+"\n"+edge+"<global-img>"+block+edge)


def raw_scores(root, screen_only=False, smol=False):
    table = ranks(root)
    images = read(root/"image_digests.csv.gz")
    hashes = {(r["uid"],r["role"]): r["file_sha256"] for r in images}
    assert len(hashes) == len(images) == 6486
    for r in images:
        assert all(r[k] == table[r["uid"]][k] for k in ("word","dataset","object"))
    seen, margins, top = {}, defaultdict(dict), {}
    times = {}
    prefix="smol_" if smol else "vl_"
    key="smolvlm" if smol else "qwen2vl"
    choices=[330,389] if smol else [32,33]
    manifest = json.loads((ROOT/(prefix+"inputs.json")).read_bytes())[key]
    for phase in (["screen"] if screen_only else ["screen","remainder"]):
        path = root/(prefix+phase+".csv.gz")
        config = json.loads((root/(prefix+phase+".json")).read_bytes())
        assert config["phase"]==phase and config["forecast_sha256"]==FILE_HASH
        assert config["repo"]==manifest["repo"] and config["revision"]==manifest["revision"]
        assert config["choice_ids"] == choices and config["precision"]=="bfloat16"
        assert config["attention"]=="sdpa" and not config["use_cache"] and config["eval"]
        assert config["output_sha256"]==digest(path)
        required={"vl_forecast.py","vl_infer.py","vl_fetch.py","vl_inputs.json",
                  "paired_data.py","inputs.json","workflow/handoff.md"}
        if smol:
            required.update({"smol_infer.py","smol_fetch.py","smol_inputs.json","workflow/smol.md"})
            assert config["bare_ids"]==[49,50] and config["image_tokens"]==405
            assert config["tiles"]==5 and config["tile_size"]==384 and config["longest_edge"]==768
            assert config["parameters"]==2246272880
            assert config["vision_attention"]=="Idefics3VisionAttention"
            assert config["text_attention"]=="LlamaSdpaAttention"
        else:
            assert config["grid_thw"]==[1,36,36]
        assert set(config["sources"])==required
        assert all(digest(ROOT/name)==d for name,d in config["sources"].items())
        times[phase] = [datetime.fromisoformat(config[k]) for k in ("start_utc","end_utc")]
        assert times[phase][0] <= times[phase][1]
        if phase=="remainder":
            assert config["screen_sha256"]==digest(root/(prefix+"screen.csv.gz"))
            assert times["screen"][1] <= times["remainder"][0]
        prompts = read(path)
        assert len(prompts)==config["queries"]=={"screen":1732,"remainder":11240}[phase]
        observed_ids = {}
        for i,r in enumerate(prompts,1):
            uid,role,slot = r["uid"], r["view"], r["object_slot"]
            assert slot == ("A" if i%2 else "B") and int(r["number"]) == i
            assert r["phase"] == phase and r["dataset"] == table[uid]["dataset"]
            assert (phase=="screen") == (table[uid]["selected"]=="1" and role!="print")
            assert r["image_sha256"]==hashes[uid,role]
            assert r["text_sha256"]==sha256(template(table[uid],slot,smol).encode()).hexdigest()
            assert len(bytes.fromhex(r["ids_sha256"]))==32 and int(r["tokens"])>(405 if smol else 324)
            assert observed_ids.setdefault(r["text_sha256"],r["ids_sha256"])==r["ids_sha256"]
            a,b,x = (float(r[col]) for col in ("logit_a","logit_b","top_logit"))
            assert all(math.isfinite(v) for v in (a,b,x)) and x>=max(a,b)
            t = int(r["top_id"])
            if t in choices:
                assert x == (a if t==choices[0] else b)
            if smol:
                for token,col in [(49,"bare_a"),(50,"bare_b")]:
                    assert math.isfinite(float(r[col])) and float(r[col])<=x
                    if t==token:
                        assert float(r[col])==x
            key = uid,role,slot
            assert key not in seen
            seen[key] = phase
            top[key] = t
            margins[uid,role][slot] = a-b if slot=="A" else b-a
            if slot=="B":
                assert previous==(uid,role)
            previous = uid,role
    expected = {(uid,v) for uid,r in table.items() for v in ("blank","print","hand")
                if not screen_only or (r["selected"]=="1" and v!="print")}
    assert set(margins)==expected and len(seen)==2*len(expected)
    for pair in margins.values():
        assert set(pair)=={"A","B"}
        pair["both"]=(pair["A"]+pair["B"])/2
    print("Rebuilt all 10 rankings, verified",len(seen),"prompted evaluations,",
          sum(x=="screen" for x in seen.values()),"from the locked subset.")
    for ds,(n,k) in QUOTA.items():
        ids = [uid for uid,r in table.items() if r["dataset"]==ds and r["selected"]=="1"]
        assert len(ids)==k
        hits = sum(margins[uid,"blank"]["both"] > 0 > margins[uid,"hand"]["both"] for uid in ids)
        print(ds, "screen failures",hits, "in", k, "pairs")
    return table,margins,top


def index_rows(root,name,fields,smol=False):
    path=root/(("smol_" if smol else "vl_")+name+(".csv.gz" if name in ("draws","margins") else ".csv"))
    rows=read(path)
    mapping={tuple(r[k] for k in fields): r for r in rows}
    assert len(mapping)==len(rows)
    return mapping


def equal(row,**target):
    for key,value in target.items():
        assert math.isclose(float(row[key]),value,rel_tol=1e-10,abs_tol=1e-10), (key,row[key],value)


def verify_upfront(root,table,margins,smol=False):
    records=index_rows(root,"screen_yield",["dataset","slot"],smol)
    assert len(records)==6
    for ds,(n,k) in QUOTA.items():
        uids=[u for u,row in table.items() if row["dataset"]==ds and int(row["position_p"])<=k]
        for slot in ("A","B","both"):
            proper=[u for u in uids if margins[u,"blank"][slot]>0]
            hits=sum(margins[u,"hand"][slot]<0 for u in proper)
            equal(records[ds,slot],checked=k,prompts=(4 if slot=="both" else 2)*k,
                  correct_blank=len(proper),hits=hits,precision=hits/k)
    print("Six phase-one summaries verified using the selected pairs only.")


def verify_all(root,table,margins,top,smol=False):
    from verify_clusters import resamples,quantile
    from itertools import groupby
    from fractions import Fraction
    choices=(330,389) if smol else (32,33)
    quality=index_rows(root,"quality",["dataset","view"],smol)
    raw=index_rows(root,"margins",["uid"],smol)
    stats=index_rows(root,"scores",["dataset","scope","slot","rule"],smol)
    ci=index_rows(root,"intervals",["dataset","scope","cluster","test","control"],smol)
    all_draws=index_rows(root,"draws",["dataset","scope","cluster","draw"],smol)
    assert (len(quality),len(raw),len(stats),len(ci),len(all_draws))==(6,2162,60,20,32000)
    for ds,(n,k) in QUOTA.items():
        uids=sorted(u for u,row in table.items() if row["dataset"]==ds)
        for u in uids:
            assert raw[u,]["dataset"]==ds and raw[u,]["selected"]==table[u]["selected"]
            for view in ("blank","print","hand"):
                equal(raw[u,],**{view+"_"+s:v for s,v in margins[u,view].items()})
        for v in ("blank","print","hand"):
            ab=[margins[u,v] for u in uids]
            U=[a["both"] for a in ab]
            A=[a["A"] for a in ab]
            B=[a["B"] for a in ab]
            different=sum((a<0,a>0)!=(b<0,b>0) for a,b in zip(A,B))
            equal(quality[ds,v],n=n,correct=sum(q>0 for q in U),negative=sum(q<0 for q in U),
                  zero=U.count(0),a_zero=A.count(0),b_zero=B.count(0),
                  opposite=sum(a*b<0 for a,b in zip(A,B)),different=different,
                  prompts=2*n,ab_top=sum(top[u,v,s] in choices for s in ("A","B") for u in uids),
                  a_correct=sum(q>0 for q in A),b_correct=sum(q>0 for q in B))
        for slot in ("A","B","both"):
            b={u:margins[u,"blank"][slot] for u in uids}
            p={u:margins[u,"print"][slot] for u in uids}
            eligible=[u for u in uids if b[u]>0]
            failures={u for u in eligible if margins[u,"hand"][slot]<0}
            for domain in ("forecast","within"):
                if domain=="forecast":
                    group=uids
                    # Break ties with the committed digest. Avoid using saved position numbers.
                    rules={s:[(int(table[u][s]),table[u]["tie"]) for u in group]
                           for s in ("b","p","h","hand_flags","print_flags")}
                    rules["uniform"]=[0]*len(group)
                    comparisons=(("p","b"),("h","p"),("hand_flags","print_flags"))
                else:
                    group=eligible
                    rules=dict(b=[b[u] for u in group],p=[p[u] for u in group],
                               flag=[p[u]>=0 for u in group],flag_blank=[(p[u]>=0,b[u]) for u in group])
                    comparisons=(("p","b"),("p","flag_blank"))
                y=[u in failures for u in group]
                m,f=len(group),len(failures)
                q=math.ceil(len(group)*0.2-1e-12)
                assert sum(y)==f and f>0
                rates={}
                for rule,scores in rules.items():
                    left, hits=q,Fraction(0)
                    for _,block in groupby(sorted(zip(scores,y)),key=lambda v:v[0]):
                        rows=list(block)
                        taken=min(left,len(rows))
                        hits+=Fraction(taken*sum(a for _,a in rows),len(rows))
                        left-=taken
                        if not left:
                            break
                    assert left==0
                    rates[rule]=float(hits/f)
                    equal(stats[ds,domain,slot,rule],n=m,k=q,failures=f,hits=float(hits),
                          recall=rates[rule],precision=float(hits/q))
                if slot!="both":
                    continue
                for cluster in ("word","object"):
                    samples=resamples(root,ds,cluster,[table[u][cluster] for u in uids],
                                      [table[u][cluster] for u in group],y,
                                      {key:rules[key] for pair in comparisons for key in pair})
                    delta=defaultdict(list)
                    for num,(size,cap,total,rec) in enumerate(samples):
                        saved=all_draws[ds,domain,cluster,str(num)]
                        equal(saved,n=size,k=cap,failures=total)
                        for a,c in comparisons:
                            col=a+"-"+c
                            if total:
                                val=rec[a]-rec[c]
                                equal(saved,**{col:val})
                                delta[col].append(val)
                            else:
                                assert saved[col]==""
                        assert {key for key in saved if "-" in key and saved[key]}==(
                            {a+"-"+c for a,c in comparisons} if total else set())
                    for a,c in comparisons:
                        values=delta[a+"-"+c]
                        equal(ci[ds,domain,cluster,a,c],valid=len(values),undefined=4000-len(values),
                              estimate=rates[a]-rates[c],low=quantile(values,.025),high=quantile(values,.975))
    print("Independent arithmetic checked 6,486 margins, 60 performance rows, 32,000 draws and 20 intervals.")


def verify_spelling(root,table,margins):
    records=index_rows(root,"tokens",["dataset","tokens"],True)
    assert len(records)==4
    rows=read(root/"smol_screen.csv.gz")+read(root/"smol_remainder.csv.gz")
    bare=defaultdict(float)
    for r in rows:
        mult=1 if r["object_slot"]=="A" else -1
        bare[r["uid"],r["view"]]+=mult*(float(r["bare_a"])-float(r["bare_b"]))
    for ds,(n,k) in QUOTA.items():
        ids={u for u,r in table.items() if r["dataset"]==ds}
        selected={u for u in ids if int(table[u]["position_p"])<=k}
        original={u for u in ids if margins[u,"blank"]["both"]>0>margins[u,"hand"]["both"]}
        other={u for u in ids if bare[u,"blank"]>0>bare[u,"hand"]}
        for variant,events,tokens in [("space",original,(330,389)),("bare",other,(49,50))]:
            count=sum(int(r["top_id"]) in tokens for r in rows if r["dataset"]==ds)
            hits=len(events & selected)
            equal(records[ds,variant],n=n,k=k,hits=hits,failures=len(events),
                  changed=len(original ^ other),prompts=n*6,ab_top=count,recall=hits/len(events))
    print("Space and no-space alternative tokens verified on identical logits.")


def verify_tokens(root, weights, screen_only=False, smol=False):
    """Optional CPU tokenizer check against the pinned fast-tokenizer definition."""
    from tokenizers import Tokenizer, AddedToken
    from hashlib import sha1
    prefix="smol_" if smol else "vl_"
    key="smolvlm" if smol else "qwen2vl"
    specs=json.loads((ROOT/(prefix+"inputs.json")).read_bytes())[key]["files"]
    folder=weights/key
    for name in ("tokenizer.json","tokenizer_config.json"):
        spec=specs[name]
        b=(folder/name).read_bytes()
        assert len(b)==spec["bytes"]
        if "sha256" in spec:
            assert sha256(b).hexdigest()==spec["sha256"]
        else:
            assert sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==spec["git"]
    tokenizer=Tokenizer.from_file(str(folder/"tokenizer.json"))
    # This release stores the two multimodal pad tokens only in the sidecar.
    extra=json.loads((folder/"tokenizer_config.json").read_bytes())["added_tokens_decoder"]
    for tok,d in sorted(extra.items(),key=lambda p:int(p[0])):
        if tokenizer.token_to_id(d["content"]) is None:
            assert d["special"]
            tokenizer.add_special_tokens([AddedToken(**d)])
        assert tokenizer.token_to_id(d["content"])==int(tok)
    options=[(" A",330),(" B",389),("A",49),("B",50)] if smol else [("A",32),("B",33)]
    for x,i in options:
        assert tokenizer.encode(x,add_special_tokens=False).ids==[i]
        if smol:
            assert tokenizer.encode("Assistant:"+x,add_special_tokens=False).ids==(
                tokenizer.encode("Assistant:",add_special_tokens=False).ids+[i])
    source=ranks(root)
    prompts=read(root/(prefix+"screen.csv.gz"))
    if not screen_only:
        prompts+=read(root/(prefix+"remainder.csv.gz"))
    expected={}
    for row in prompts:
        key=row["text_sha256"]
        if key not in expected:
            msg=expanded(source[row["uid"]],row["object_slot"],smol)
            ids=tokenizer.encode(msg,add_special_tokens=False).ids
            if smol:
                assert ids.count(49153)==405 and ids[-1]==42
            digest_id=sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()
            expected[key]=(digest_id,len(ids))
        assert expected[key]==(row["ids_sha256"],int(row["tokens"]))
    print("Verified token IDs in",len(prompts),"prompts and",len(options),"answer tokens.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path,nargs="?",default=Path("results"))
    parser.add_argument("--screen-only",action="store_true")
    parser.add_argument("--tokens",type=Path,help="Also check token sequences with the pinned tokenizer")
    parser.add_argument("--raw-only",action="store_true")
    parser.add_argument("--smol",action="store_true",help="Inspect SmolVLM on the same rankings")
    args=parser.parse_args()
    table, margins, top=raw_scores(args.results,args.screen_only,args.smol)
    if not args.raw_only:
        verify_upfront(args.results,table,margins,args.smol)
        if not args.screen_only:
            verify_all(args.results,table,margins,top,args.smol)
            if args.smol:
                verify_spelling(args.results,table,margins)
    if args.tokens:
        verify_tokens(args.results,args.tokens,args.screen_only,args.smol)

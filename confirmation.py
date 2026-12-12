"""Run the separate ConvNeXt check. Save all live selections before the evaluation grid."""
import argparse
import json
from pathlib import Path
import platform

import numpy as np
import torch
import torch.nn.functional as F
import open_clip
import timm

import fetch
from exact import filter_exact
from live_check import pairs_without_hand
from measure_time import prepare, compare, endpoint, BATCH
from metrics import budget
from opacity import select
from paired_data import DATASETS, templates, load
from project import write_rows
from split_search import select_split, pilot_rank

LOCK=json.loads(Path(__file__).with_name("confirmation_inputs.json").read_bytes())
NAME="conv"
POLICIES=("full","sample","filter")


def load_checkpoint(cache):
    file,=LOCK[NAME]["files"]
    path=cache/NAME/file
    if not fetch.valid(path,LOCK[NAME]["files"][file]):
        raise ValueError("The ConvNeXt checkpoint differs from its pinned release")
    assert open_clip.__version__=="2.30.0" and timm.__version__=="1.0.11"
    model,_,proc=open_clip.create_model_and_transforms("convnext_base",pretrained=None)
    state=torch.load(path,map_location="cpu",weights_only=True)
    model.load_state_dict(state,strict=True)
    assert sum(p.numel() for p in model.parameters())==151518849
    assert all(t.dtype==torch.float32 for t in model.parameters())
    return model.eval(),lambda images:torch.stack([proc(im) for im in images])


def load_text(cache,model,labels):
    prompts=templates(cache)
    tokens=open_clip.get_tokenizer("convnext_base")([p.format(c) for c in labels for p in prompts])
    enc=torch.cat([model.encode_text(x.to("cuda")).cpu() for x in tokens.split(128)])
    text=F.normalize(enc.reshape(len(labels),len(prompts),-1).mean(1),dim=-1)
    assert torch.isfinite(text).all()
    return dict(zip(labels,text.numpy().astype(np.float64)))


def direct(ds,rows,encoder,pre,diff):
    assert not any("hand" in r for r in rows)
    b,p=(prepare(rows,pre,role) for role in ("blank","print"))
    assert b.shape==p.shape==(len(rows),3,224,224)
    base=endpoint(encoder,b,diff)
    assert (base!=0).all()
    eligible=np.flatnonzero(base>0)
    n=len(eligible)
    k=budget(n,20)
    seed=907100+list(DATASETS).index(ds)
    ids=np.random.default_rng(seed).choice(n,32,replace=False)
    queries=[dict(dataset=ds,method="blank",step=0,uid=r["uid"],level=0,margin=v)
             for r,v in zip(rows,base)]
    weights,runs=[],[]
    for name in POLICIES:
        seen=set()
        steps=0
        def ask(indices,j):
            nonlocal steps
            ix=eligible[indices]
            result=[]
            for start in range(0,len(ix),BATCH):
                sub=ix[start:start+BATCH]
                sel=torch.as_tensor(sub,device="cuda")
                x=p.index_select(0,sel)
                if j!=32:
                    x=(1-j/32)*b.index_select(0,sel)+(j/32)*x
                result.append(compare(encoder,x,diff[sub]))
            ans=np.concatenate(result)
            assert (ans!=0).all()
            for i,v in zip(ix,ans):
                assert (i,j) not in seen
                seen.add((i,j))
                queries.append(dict(dataset=ds,method=name,step=steps,uid=rows[i]["uid"],level=j,margin=v))
            steps+=1
            return ans<0

        if name=="full":
            w,c,trace=select(n,k,ask)
            log=dict(calls=c,rounds=len(trace),first=32)
        elif name=="sample":
            rank,_=pilot_rank(n,k,32)
            w,log=select_split(n,k,ask,ids=ids,rank=rank)
        else:
            w,log=filter_exact(n,k,ask,ids=ids)
        assert len(seen)==log["calls"] and steps==log["rounds"]
        runs.append(dict(dataset=ds,method=name,seed=seed if name!="full" else "",
                         members=" ".join(map(str,ids)) if name!="full" else "",n=n,k=k,
                         first=log["first"],calls=len(seen),rounds=steps))
        weights.extend(dict(dataset=ds,method=name,uid=rows[i]["uid"],prob=v)
                       for i,v in zip(eligible,w))
        print("Live",ds,name,n,k,len(seen),steps,flush=True)
    return queries,weights,runs


def evaluate(ds,rows,encoder,pre,diff,cache):
    assert not any("hand" in r for r in rows)
    b,p=(prepare(rows,pre,role) for role in ("blank","print"))
    views={"b":endpoint(encoder,b,diff)}
    for j in range(1,33):
        x=p if j==32 else (1-j/32)*b+(j/32)*p
        views["p" if j==32 else f"g{j:02d}"]=endpoint(encoder,x,diff)
        del x
        if j%4==0:
            print("Grid",ds,j,"of 32",flush=True)
    del b,p
    hand=load(cache,ds)
    assert [r["uid"] for r in hand]==[r["uid"] for r in rows]
    views["h"]=endpoint(encoder,prepare(hand,pre,"hand"),diff)
    assert all(np.isfinite(x).all() for x in views.values())
    return [dict(dataset=ds,uid=r["uid"],object=r["object"],word=r["word"],model=NAME,
                 **{key:values[i] for key,values in views.items()}) for i,r in enumerate(rows)]


@torch.inference_mode()
def run(options):
    assert torch.cuda.is_available()
    torch.manual_seed(1701)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    folder=options.results
    folder.mkdir(exist_ok=True,parents=True)
    if any((folder/name).exists() for name in ("confirmation_runs.csv.gz","grid_conv.csv.gz")):
        raise FileExistsError("Choose a fresh output folder for this measurement")
    fetch.LOCK.update(LOCK)
    for file in LOCK[NAME]["files"]:
        fetch.download((NAME,file,options.cache,options.endpoint))
    model,pre=load_checkpoint(options.cache)
    model=model.to("cuda")
    encoder=lambda x:model.encode_image(x,normalize=True)
    data={ds:pairs_without_hand(options.cache,ds) for ds in DATASETS}
    labels=sorted({r[a] for ds in data.values() for r in ds for a in ("object","word")})
    text=load_text(options.cache,model,labels)
    diffs={ds:np.stack([text[r["object"]]-text[r["word"]] for r in rows]) for ds,rows in data.items()}
    config=dict(checkpoint=NAME,revision=LOCK[NAME]["revision"],torch=torch.__version__,
                python=platform.python_version(),numpy=np.__version__,open_clip=open_clip.__version__,
                timm=timm.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),
                batch=BATCH,precision="FP32",parameters=sum(p.numel() for p in model.parameters()))
    (folder/"confirmation_config.json").write_bytes((json.dumps(config,indent=2)+"\n").encode())
    logs={name:[] for name in ("queries","weights","runs")}
    for ds,rows in data.items():
        for records,part in zip(logs.values(),direct(ds,rows,encoder,pre,diffs[ds])):
            records.extend(part)
        torch.cuda.empty_cache()
    for key,events in logs.items():
        write_rows(events,folder/("confirmation_"+key+".csv.gz"))
    print("Saved all three selections on both collections. Beginning grid and outcome evaluation.",flush=True)
    table=[]
    for ds,rows in data.items():
        table.extend(evaluate(ds,rows,encoder,pre,diffs[ds],options.cache))
        torch.cuda.empty_cache()
    write_rows(table,folder/"grid_conv.csv.gz")
    print("Complete",len(table),"scenes",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--endpoint",default="https://huggingface.co")
    run(p.parse_args())

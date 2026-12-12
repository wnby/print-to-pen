"""Measure complete B/32 policies. Only known blank margins enter from saved scores."""
import argparse
import csv
from functools import lru_cache
import gc
import gzip
import json
import math
from pathlib import Path
from time import get_clock_info, perf_counter_ns

import numpy as np
import PIL
import torch
import transformers

from card_pixels import glyphs
from encode import load_model
from fetch import LOCK
from fit_pixels import fit_patch
from paired_data import load, rgb
from project import write_rows
from second_infer import checked_ink, configure, source_record
from second_panel import load_design, PEOPLE, signature, DESIGN
from writer_infer import direction_vectors, file_sha, scores
from writer_pixels import background, cards, mount
from writer_sources import HERE, require, csv_bytes, stamp

SINGLE = ('direct','blank','partial','full')
MANY = ('blank','first','print','tier')
SIZE = 32


def blanks(path, scenes):
    # Parse the shared ledger once, retaining a projection with no print or hand values.
    out = {}
    with gzip.open(path,'rt',encoding='utf8',newline='') as f:
        for row in csv.DictReader(f):
            if row['model']=='b32' and row.get('prompt','ensemble')=='ensemble':
                key = row['uid']
                require(key not in out, 'Repeated blank')
                out[key] = float(row['b'])
    require(set(out)=={s['uid'] for s in scenes} and all(map(math.isfinite,out.values())), 'Blanks')
    return {i:out[r['uid']] for i,r in enumerate(scenes) if out[r['uid']]>0}


def once(env, setting, trial, position, rule):
    model,proc,diff,scenes,objects,ink,known = env
    multiple = setting=='second'
    n = len(known)
    k = (n+4)//5
    cards.cache_clear()
    glyphs.cache_clear()
    gc.collect()
    rows = []
    batches = 0

    @lru_cache(maxsize=None)
    def patch(w,word):
        return fit_patch(ink[w,word],word)[0]

    def image(role,i,w):
        if not multiple:
            return rgb(scenes[i],role)
        word=scenes[i]['word']
        return mount(objects[i],cards(word)[1] if role=='print' else patch(w,word))

    def query(stage,role,jobs):
        nonlocal batches
        margins=[]
        for pos in range(0,len(jobs),SIZE):
            sub=jobs[pos:pos+SIZE]
            images=[image(role,i,w) for i,w in sub]
            values=scores(model,proc,images,diff[[i for i,w in sub]],'cuda')
            batches+=1
            for (i,w),v in zip(sub,values):
                rows.append(dict(setting=setting,trial=trial,position=position,rule=rule,
                                 query=len(rows)+1,batch=batches,stage=stage,role=role,
                                 uid=scenes[i]['uid'],writer=w,margin=v))
            margins.extend(values)
        return margins

    def ranked(values):
        return sorted(values,key=lambda i:(values[i],scenes[i]['uid']))

    def distribute(order,writers,allowance):
        base,extra=divmod(allowance,len(writers))
        return [(i,w) for j,w in enumerate(writers) for i in order[:base+(j<extra)]]

    torch.cuda.synchronize()
    start_time=stamp()
    start=perf_counter_ns()
    first=''
    if rule=='direct':
        jobs=[(i,'') for i in known]
    elif not multiple:
        order=ranked(known)
        if rule!='blank':
            ids=order[:(2*n+4)//5] if rule=='partial' else list(known)
            order=ranked(dict(zip(ids,query('rank','print',[(i,'') for i in ids]))))
        jobs=[(i,'') for i in order[:k]]
    else:
        j=8*trial
        writers=PEOPLE[j:]+PEOPLE[:j]
        if rule=='blank':
            jobs=distribute(ranked(known),writers,n+32*k)
        elif rule=='first':
            first=writers[0]
            h=query('rank','hand',[(i,first) for i in known])
            jobs=distribute(ranked(dict(zip(known,h))),writers[1:],32*k)
        else:
            p=dict(zip(known,query('rank','print',[(i,'') for i in known])))
            order=ranked(p if rule=='print' else {i:(p[i]>=0,known[i]) for i in known})
            jobs=distribute(order,writers,32*k)
    torch.cuda.synchronize()
    mid=perf_counter_ns()
    rank_calls=len(rows)
    rank_batches=batches
    query('review','hand',jobs)
    hits=sum(r['role']=='hand' and r['margin']<0 for r in rows)
    torch.cuda.synchronize()
    end=perf_counter_ns()
    stats=dict(setting=setting,trial=trial,position=position,rule=rule,first=first,start_utc=start_time,
               end_utc=stamp(),n=n,k=k,rank_calls=rank_calls,review_calls=len(jobs),
               calls=len(rows),rank_batches=rank_batches,batches=batches,hits=hits,
               rank_ns=mid-start,review_ns=end-mid,total_ns=end-start)
    cost=n+32*k if multiple else {'direct':n,'blank':k,'full':n+k,'partial':(2*n+4)//5+k}[rule]
    require(len(rows)==cost and len({(r['uid'],r['role'],r['writer']) for r in rows})==cost,
            'Duplicate or missing calls')
    patch.cache_clear()
    print(setting,trial,position,rule,len(rows),batches,hits,round((end-start)/1e9,3),flush=True)
    return stats,rows

@torch.inference_mode()
def run(args):
    configure()
    dest=args.results
    files=('direct_trials.csv','direct_queries.csv.gz','direct_time.json')
    require(all(not (dest/q).exists() for q in files),'Use a new folder to preserve measurements')
    require(torch.cuda.is_available(),'Timing requires a CUDA device')
    ref=args.source
    meta=dict(start=stamp(),source_sha256={**source_record(),'direct_time.py':file_sha(HERE/'direct_time.py')},
              inputs=signature(dest,DESIGN+('second_ranks.csv.gz','second_issue.json','second_ink.json')),
              originals=signature(ref,('scam.csv.gz','rta.csv.gz')),text_sha256={},
              revision=LOCK['b32']['revision'],batch=SIZE,torch=str(torch.__version__),
              cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
              transformers=transformers.__version__,pillow=PIL.__version__,numpy=np.__version__,
              clock=vars(get_clock_info('perf_counter')),warmup_batches=3)
    model,tok,proc=load_model(args.cache,'b32','cuda')
    trials,queries=[],[]
    for setting in ('scam','rta','second'):
        many=setting=='second'
        if many:
            scenes,photos,crops,_=load_design(args.writer_cache,dest,ref)
            objects=[background(photos[r['uid']]) for r in scenes]
            ink=checked_ink(args.writer_cache,dest,crops)
            path=dest/'second_ranks.csv.gz'
            blank=[mount(objects[i],cards(r['word'])[0]) for i,r in enumerate(scenes[:SIZE])]
        else:
            scenes=load(args.cache,setting)
            objects=ink=None
            path=ref/(setting+'.csv.gz')
            blank=[rgb(r,'blank') for r in scenes[:SIZE]]
        known=blanks(path,scenes)
        diff,sha=direction_vectors(model,tok,scenes,args.cache,'b32','cuda')
        meta['text_sha256'][setting]=sha
        if many:
            require(sha==json.loads((dest/'second_issue.json').read_bytes())['runs']['b32']['text_sha256'],
                    'Text features changed between passes')
        for _ in range(meta['warmup_batches']):
            scores(model,proc,blank,diff[:SIZE],'cuda')
        methods=MANY if many else SINGLE
        for trial in range(4):
            for pos,t in enumerate([0,1,3,2]):
                method=methods[(t+trial)%4]
                info,log=once((model,proc,diff,scenes,objects,ink,known),setting,trial,pos,method)
                trials.append(info)
                queries.extend(log)
    require(len(trials)==48,'Trials missing')
    meta['end']=stamp()
    (dest/files[0]).write_bytes(csv_bytes(trials))
    write_rows(queries,dest/files[1])
    meta.update(outputs=signature(dest,files[:2]),queries=len(queries),trials=len(trials))
    (dest/files[2]).write_bytes((json.dumps(meta,indent=2)+'\n').encode('utf8'))
    print(meta['trials'],'trials,',len(queries),'queries.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=Path('cache'))
    p.add_argument('--writer-cache',type=Path,default=Path('writer-cache'))
    p.add_argument('--results',type=Path,default=Path('results'),help='Contains second panel issuance and scans receipt')
    p.add_argument('--source',type=Path,default=Path('results'),help='Contains the original paired and writer ledgers')
    run(p.parse_args())

"""Replay each live choice from earlier queries. With --after also compare dense outcomes."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path
import statistics as stats

HERE=Path(__file__).resolve().parent
SETTINGS=('scam','rta','second')
PHOTOS=('direct','blank','partial','full')
PANEL=('blank','first','print','tier')
AUTHORS=tuple('%04d'%j for j in range(182,214))


def read(path):
    opener=gzip.open if path.name.endswith('.gz') else open
    with opener(path,'rt',newline='',encoding='utf8') as f:
        yield from csv.DictReader(f)


def save(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def references(root,tag,after):
    many=tag=='second'
    base={}
    truth={}
    for r in read(root/('second_ranks.csv.gz' if many else tag+'.csv.gz')):
        if r['model']!='b32' or r.get('prompt','ensemble')!='ensemble':
            continue
        uid=r['uid']
        if float(r['b'])>0:
            assert uid not in base
            base[uid]=float(r['b'])
            if after:
                truth['print',uid,'']=float(r['p'])
                if not many:
                    truth['hand',uid,'']=float(r['h'])
    if many and after:
        for r in read(root/'second_hand.csv.gz'):
            if r['model']=='b32' and r['uid'] in base:
                truth['hand',r['uid'],r['writer']]=float(r['h'])
    if after:
        assert len(truth)==(33 if many else 2)*len(base)
    return base,truth


def intended(base,trial,rule,lookup):
    """Construct the two ordered sets based on blank and, only if paid, rank answers."""
    n=len(base)
    count=math.ceil(.2*n)
    order=sorted(base,key=lambda key:(base[key],key))
    uids=sorted(base)
    pay=[]
    if rule=='direct':
        return [],[('hand',i,'') for i in uids]
    if trial['setting']!='second':
        if rule!='blank':
            sample=order[:math.ceil(.4*n)] if rule=='partial' else uids
            pay=[('print',i,'') for i in sample]
            order=sorted(sample,key=lambda i:(lookup['print',i,''],i))
        return pay,[('hand',i,'') for i in order[:count]]
    offset=8*int(trial['trial'])
    writers=sorted(AUTHORS,key=lambda w:(int(w)-182-offset)%32)
    budget=n+32*count
    if rule=='first':
        ref=writers.pop(0)
        assert ref==trial['first']
        pay=[('hand',i,ref) for i in uids]
        order=sorted(uids,key=lambda i:(lookup['hand',i,ref],i))
    if rule in ('tier','print'):
        pay=[('print',i,'') for i in uids]
        if rule=='tier':
            order=sorted(order,key=lambda i:lookup['print',i,'']>=0)
        else:
            order=sorted(uids,key=lambda i:(lookup['print',i,''],i))
    requests=[]
    for j,w in enumerate(writers):
        places=len(range(j,budget-len(pay),len(writers)))
        requests.extend(('hand',i,w) for i in order[:places])
    return pay,requests


def check_trial(rows,trial,base,truth):
    rule=trial['rule']
    n=len(base)
    assert (int(trial['n']),int(trial['k']))==(n,math.ceil(n/5))
    assert bool(trial['first'])==(rule=='first')
    order=[]
    seen={}
    paid={}
    for i,x in enumerate(rows,1):
        assert all(trial[a]==x[a] for a in ('setting','rule','trial','position'))
        key=(x['role'],x['uid'],x['writer'])
        assert int(x['query'])==i and key not in seen and key[1] in base
        order.append(key)
        seen[key]=float(x['margin'])
        assert math.isfinite(seen[key]) and abs(seen[key])<=2.00001
        if x['stage']=='rank':
            paid[key]=seen[key]
    a,b=intended(base,trial,rule,paid)
    assert order==a+b and list(paid)==a
    assert int(trial['rank_calls'])==len(a) and int(trial['review_calls'])==len(b)
    assert int(trial['calls'])==len(rows)
    rb=math.ceil(len(a)/32)
    assert rb==int(trial['rank_batches'])
    assert rb+math.ceil(len(b)/32)==int(trial['batches'])
    assert [int(x['batch']) for x in rows]==[i//32+1 for i in range(len(a))]+[rb+i//32+1 for i in range(len(b))]
    assert [x['stage'] for x in rows]==['rank']*len(a)+['review']*len(b)
    hits=sum(k[0]=='hand' and v<0 for k,v in seen.items())
    assert hits==int(trial['hits'])
    start,end=(datetime.fromisoformat(trial[q+'_utc']) for q in ('start','end'))
    t,hr,ht=(int(trial[q+'_ns']) for q in ('total','rank','review'))
    # The system UTC clock advanced during one test. The monotonic timer is separate.
    # Account for that event only when checking the second-resolution UTC log.
    event=json.loads((HERE/'workflow/clock_event.json').read_bytes())
    old,new=(datetime.fromisoformat(event[q+'_utc'][:26]+'+00:00') for q in ('old','new'))
    jump=(new-old).total_seconds()
    assert int(1000*jump)==event['advance_ms']
    contained=start<=old<new<=end
    if trial['start_utc']=='2026-12-12T17:22:54+00:00':
        assert contained and (trial['setting'],trial['trial'],rule)==('second','0','blank')
    wall=(end-start).total_seconds()-(jump if contained else 0.)
    assert t==hr+ht and min(hr,ht)>0 and abs(wall-t/1e9)<=1.01
    if truth:
        c,d=intended(base,trial,rule,truth)
        assert set(c)==set(a)
        return dict(setting=trial['setting'],trial=trial['trial'],rule=rule,calls=len(seen),
                    sign_changes=sum((v<0)!=(truth[k]<0) for k,v in seen.items()),
                    max_abs=max(abs(v-truth[k]) for k,v in seen.items()),
                    replaced=len(set(d)-set(b)),hits=hits,
                    dense_hits=sum(k[0]=='hand' and truth[k]<0 for k in c+d))


def audit(folder,after,verify=False):
    meta=json.loads((folder/'direct_time.json').read_bytes())
    assert meta['trials']==48 and meta['batch']==32
    assert meta['clock']['monotonic'] and not meta['clock']['adjustable']
    for group in ('inputs','originals','outputs','source_sha256'):
        for name,value in meta[group].items():
            assert sha256(((HERE if group=='source_sha256' else folder)/name).read_bytes()).hexdigest()==value,name
    trial_rows=list(read(folder/'direct_trials.csv'))
    queries=defaultdict(list)
    for x in read(folder/'direct_queries.csv.gz'):
        queries[x['setting'],x['trial'],x['rule']].append(x)
    assert sum(map(len,queries.values()))==meta['queries']
    assert len(trial_rows)==len(queries)==48
    previous=meta['start']
    summary,comparison=[],[]
    for ds in SETTINGS:
        base,truth=references(folder,ds,after)
        methods=PANEL if ds=='second' else PHOTOS
        adjacent=Counter()
        for i,sequence in enumerate(('0132','1203','2310','3021')):
            seq=[methods[int(j)] for j in sequence]
            adjacent.update(zip(seq[:-1],seq[1:]))
            for j,rule in enumerate(seq):
                t=trial_rows.pop(0)
                assert [t[k] for k in ['setting','trial','position','rule']]==[ds,str(i),str(j),rule]
                assert previous<=t['start_utc']<=t['end_utc']<=meta['end']
                previous=t['end_utc']
                rows=queries.pop((ds,str(i),rule))
                checked=check_trial(rows,t,base,truth)
                if after:
                    comparison.append(checked)
                summary.append({**t,'seconds':int(t['total_ns'])/1e9})
        assert len(adjacent)==12 and all(x==1 for x in adjacent.values())
    assert not queries and not trial_rows
    print(len(summary),'ordered trials and',meta['queries'],'charged queries checked.')
    grouped=[]
    for ds in SETTINGS:
        for rule in (PANEL if ds=='second' else PHOTOS):
            group=[t for t in summary if (t['setting'],t['rule'])==(ds,rule)]
            one={}
            for key in ('n','k','rank_calls','review_calls','calls','batches'):
                one[key],={int(r[key]) for r in group}
            hits=[int(r['hits']) for r in group]
            seconds=[r['seconds'] for r in group]
            grouped.append(dict(setting=ds,rule=rule,**one,min_hits=min(hits),max_hits=max(hits),
                                median=stats.median(seconds),min_seconds=min(seconds),max_seconds=max(seconds)))
            print(ds,rule,one['calls'],one['batches'],hits,round(stats.median(seconds),4))
    if after:
        print('Compared with dense scores. Changes in sign, selected places, total absolute hit count differences, maximum margin difference')
        print(sum(q['sign_changes'] for q in comparison),sum(q['replaced'] for q in comparison),
              sum(abs(q['hits']-q['dense_hits']) for q in comparison),max(q['max_abs'] for q in comparison))
        for name,rows in [('direct_summary.csv',grouped),('direct_agreement.csv',comparison)]:
            if verify:
                assert list(read(folder/name))==[{k:str(v) for k,v in q.items()} for q in rows]
            else:
                save(folder/name,rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path('results'))
    parser.add_argument('--after',action='store_true',help='Compare to complete reference ledgers and save summaries')
    parser.add_argument('--verify',action='store_true',help='Recalculate all summaries and compare without writing')
    if not __debug__:
        parser.error('Require assertions')
    opts=parser.parse_args()
    audit(opts.results,opts.after or opts.verify,opts.verify)

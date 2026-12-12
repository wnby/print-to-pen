"""Independent accounting for the disjoint panel. --draws checks every policy on every draw."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from verify_reuse import records, index, integer_lists, close, calculate
from verify_second_issue import verify as priorities
from verify_second_release import verify as release

MODELS='b32 b16 l14 laion siglip siglip2'.split()
CANDIDATES=('blank','first','print','tier')
RULES=CANDIDATES+('pick',)
WRITERS=tuple(str(i).zfill(4) for i in range(182,214))
HERE=Path(__file__).resolve().parent


def advance(root):
    # Reconstruct the old means from raw hits and denominators in the old cost tables.
    rates={}
    for r in records(root,'fit_cost'):
        if r['w']=='32':
            rates[r['model'],r['rule'],r['render']]=float(r['expected_hits'])/int(float(r['expected_failures']))
    for r in records(root,'fit_summary'):
        if r['group']=='all':
            for view in ('box','fit'):
                rates[r['model'],'tier',view]=float(r[view+'_tier'])
    choices=index(root,'second_choice','model','rule')
    result={}
    for m in MODELS:
        i=max(CANDIDATES,key=lambda t:rates[m,t,'box']+rates[m,t,'fit'])
        result[m]=i
        for name in CANDIDATES:
            r=choices.pop((m,name))
            loc=[rates[m,name,v] for v in ('box','fit')]
            close(r['box'],loc[0])
            close(r['fit'],loc[1])
            close(r['mean'],mean(loc))
            assert int(r['chosen'])==(name==i)
    assert not choices
    return result


def provenance(root):
    priorities(root)
    read=lambda s: json.loads((root/(s+'.json')).read_bytes())
    rec=json.loads((HERE/'workflow/second_release.json').read_bytes())
    release(rec)
    early,ink,clock,late=map(read,['second_issue','second_ink','direct_time','second_measure'])
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    assert early['end']<ink['start_utc']<=ink['end_utc']<=clock['start']<clock['end']<=late['start']
    assert early['source_sha256']==late['source_sha256'] and late['batch']==32
    for key in ('design','earlier'):
        assert early[key]==late[key]
    for name,expected in late['source_sha256'].items():
        assert digest(HERE/name)==expected,name
    for group in ('design','earlier','before_measure'):
        for name,expected in late[group].items():
            assert digest(root/name)==expected,name
    assert late['hand_sha256']==digest(root/'second_hand.csv.gz')
    assert ink['issue_sha256']==digest(root/'second_issue.json')
    for field in ('second_patches.csv','second_composites.csv.gz'):
        assert late[field]==digest(root/field)
    for rec,count in [(early,1536),(late,24576)]:
        assert list(rec['runs'])==MODELS
        stamp=rec['start']
        for key,q in rec['runs'].items():
            assert stamp<=q['begin']<=q['end']<=rec['end']
            stamp=q['end']
            assert q['margins']==count and q['text_sha256']==early['runs'][key]['text_sha256']
            assert q['revision']==early['runs'][key]['revision']
    assert clock['text_sha256']['second']==late['runs']['b32']['text_sha256']
    assert len(ink['ranges'])==36 and sum(x[2] for x in ink['ranges'])==384
    old=list(records(root,'writer_scenes'))
    scenes=list(records(root,'second_scenes'))
    for field,count in [('sha256',768),('word',12),('object',32)]:
        group={s[field] for s in scenes}
        assert len(group)==count and group.isdisjoint(s[field] for s in old)
    assert set(Counter((r['object'],r['word']) for r in scenes).values())=={2}
    assert set(WRITERS).isdisjoint(r['writer'] for r in records(root,'writer_members'))
    bits=index(root,'second_patches','writer','word')
    members=index(root,'second_members','writer','word')
    assert set(bits)==set(members)=={(w,r['word']) for w in WRITERS for r in scenes}
    assert {w+'/'+t:r['scan_sha256'] for (w,t),r in bits.items()}==ink['scans']
    comps=index(root,'second_composites','writer','uid')
    assert set(comps)=={(w,r['uid']) for w in WRITERS for r in scenes}
    assert len(set(q['sha256'] for q in comps.values()))==24576
    print('Matched both phases and the timing receipts. Disjoint photos, classes, writers and words.')
    return scenes


def collect(root,scenes,pick):
    labels=index(root,'second_ranks','model','uid')
    margins=index(root,'second_hand','model','uid','writer')
    policies=index(root,'second_policies','model','rule')
    refs=index(root,'second_first','model','writer')
    overall=index(root,'second_overall','rule')
    pools,values={},{}
    total_calls=0
    for m in MODELS:
        pool=[]
        for row in scenes:
            name=row['uid']
            r=labels.pop((m,name))
            h=[float(margins.pop((m,name,w))['h']) for w in WRITERS]
            assert all(math.isfinite(x) and abs(x)<=2.00001 for x in h)
            if float(r['b'])>0:
                pool.append((row,float(r['b']),float(r['p']),h))
        pools[m]=pool
        n=len(pool)
        k=math.ceil(n/5)
        calls=n+32*k
        total_calls+=calls
        counts=[sum(v<0 for v in q[3]) for q in pool]
        f=sum(counts)
        assert f>0
        results={}
        for t,key,places in [('blank',lambda r:r[1],calls),('print',lambda r:r[2],32*k),
                             ('tier',lambda r:(r[2]>=0,r[1]),32*k)]:
            u=integer_lists(list(map(key,pool)))(places,32)
            close(math.fsum(u)*32,places)
            results[t]=math.fsum(b*x for b,x in zip(u,counts))
        conditional=[]
        for j,w in enumerate(WRITERS):
            order=[q[3][j] for q in pool]
            first_hits=sum(x<0 for x in order)
            v=integer_lists(order)(32*k,31)
            close(math.fsum(v)*31,32*k)
            other=math.fsum(p*(cnt-int(h<0)) for cnt,h,p in zip(counts,order,v))
            both=first_hits+other
            u=refs.pop((m,w))
            for field,val in zip(('first_hits','other_hits','hits','failures','recall'),
                                 (first_hits,other,both,f,both/f)):
                close(u[field],val)
            conditional.append(both)
        results['first']=mean(conditional)
        results['pick']=results[pick[m]]
        for t in RULES:
            r=policies.pop((m,t))
            applied=pick[m] if t=='pick' else t
            p=n if applied in ('print','tier') else 0
            assert r['applied']==applied and (n,k,calls,p,calls-p,f)==tuple(int(r[field]) for field in
                    ['n','k','calls','print_calls','hand_calls','failures'])
            close(r['hits'],results[t])
            close(r['recall'],results[t]/f)
            values[m,t]=(results[t],f)
    assert not labels and not margins and not policies and not refs
    final={}
    for t in RULES:
        r=overall.pop((t,))
        num=math.fsum(values[m,t][0] for m in MODELS)
        den=sum(values[m,t][1] for m in MODELS)
        assert int(r['calls'])==total_calls and int(r['failures'])==den
        close(r['hits'],num)
        final['mean',t]=mean(values[m,t][0]/values[m,t][1] for m in MODELS)
        final['pooled',t]=num/den
        for key in ['mean','pooled']:
            close(r[key],final[key,t])
    assert not overall
    print('Verified all 147,456 joins, 192 first-writer conditions and 30 policy outcomes.')
    return pools,final

def reconstruct(group,counts,axis,labels,rows,key,pick):
    """Use two adjacent integral cutoffs on a sorted copy of each weighted sample."""
    import numpy as np
    ids=[labels.index(z[0][axis]) for z in group]
    mass=np.asarray(counts,dtype=np.int32)
    pbf=calculate(group,ids,mass)
    copies=mass[:,ids]
    fail=np.array([sum(x<0 for x in q[3]) for q in group])
    n=copies.sum(1)
    den=copies@fail
    k=np.ceil(n/5).astype(int)
    # Independently order the two flag groups. A partial tie uses a shared weight.
    tier=sorted(range(len(group)),key=lambda i:(group[i][2]>=0,group[i][1]))
    keys=[(group[i][2]>=0,group[i][1]) for i in tier]
    starts=[0]+[i for i in range(1,len(keys)) if keys[i]!=keys[i-1]]
    weight=np.add.reduceat(copies[:,tier],starts,axis=1)
    wins=np.add.reduceat(copies[:,tier]*fail[tier],starts,axis=1)
    before=weight.cumsum(1)-weight
    keep=np.clip((k[:,None]-before)/np.maximum(weight,1),0,1)
    col={'tier':(keep*wins).sum(1)}
    for j,t in enumerate(('print','blank','first')):
        col[t]=np.nan_to_num(pbf[:,j])*den
    col['pick']=col[pick]
    for i,row in enumerate(rows):
        assert (n[i],k[i],den[i])==tuple(int(row[key+'_'+s]) for s in ('n','k','f'))
        for name,values in col.items():
            close(row[key+'_'+name],values[i])


def boot(root,scenes,pools,point,chosen,draws):
    intervals=index(root,'second_intervals','averaging','axis','left','right')
    transcript=iter(records(root,'second_draws'))
    for axis,seed in [('object',86301),('word',86302)]:
        labels=sorted({r[axis] for r in scenes})
        size=len(labels)
        rows=[next(transcript) for _ in range(4000)]
        counts=[[int(v) for v in r['counts'].split()] for r in rows]
        assert all(len(v)==sum(v)==size and min(v)>=0 for v in counts)
        if draws:
            import numpy as np
            simulated=np.random.default_rng(seed).multinomial(size,[1/size]*size,size=4000)
            assert np.array_equal(simulated,counts)
            for m,g in pools.items():
                reconstruct(g,counts,axis,labels,rows,m,chosen[m])
        data=[]
        for i,r in enumerate(rows):
            assert i==int(r['draw']) and r['axis']==axis
            den=[int(r[m+'_f']) for m in MODELS]
            assert int(r['valid'])==(min(den)>0)
            if min(den)<=0:
                continue
            vals={}
            for rule in RULES:
                hits=[float(r[m+'_'+rule]) for m in MODELS]
                for v,f in zip(hits,den):
                    assert 0<=v<=f+1e-10
                vals['mean',rule]=mean(h/f for h,f in zip(hits,den))
                vals['pooled',rule]=sum(hits)/sum(den)
            data.append(vals)
        for mode in ('mean','pooled'):
            for a in ('print','pick'):
                for b in CANDIDATES:
                    if a==b:
                        continue
                    row=intervals.pop((mode,axis,a,b))
                    assert (size,4000,len(rows)-len(data))==tuple(int(row[k]) for k in ('clusters','draws','omitted'))
                    close(row['estimate'],point[mode,a]-point[mode,b])
                    values=sorted(v[mode,a]-v[mode,b] for v in data)
                    for col,q in [('low',.025),('high',.975)]:
                        t=(len(values)-1)*q
                        x,y=values[math.floor(t)],values[math.ceil(t)]
                        close(row[col],x+(t-int(t))*(y-x))
        print(axis,len(data),'valid paired contrasts, all intervals checked',
              'with a second algorithm for all allocations' if draws else 'from recorded hit counts')
    assert next(transcript,None) is None and not intervals


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',nargs='?',type=Path,default=HERE/'results')
    parser.add_argument('--draws',action='store_true')
    if not __debug__:
        parser.error('Require assertions')
    args=parser.parse_args()
    photos=provenance(args.results)
    choices=advance(args.results)
    built,summary=collect(args.results,photos,choices)
    boot(args.results,photos,built,summary,choices,args.draws)

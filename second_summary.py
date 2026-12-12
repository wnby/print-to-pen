"""Apply the previously chosen rules to the disjoint 32-writer panel."""
import argparse
import math
from pathlib import Path

import numpy as np

from project import write_rows
from reuse import eligible, locate, specific, split
from second_panel import MODELS, PEOPLE, POLICIES, choose
from writer_sources import require, csv_bytes
from writers import read

RULES=POLICIES+('pick',)
AXES={'object':86301,'word':86302}
DRAWS=4000
CONTRASTS=[('pick',x) for x in POLICIES]+[('print',x) for x in POLICIES if x!='print']


def load(root):
    scenes=list(read(root,'second_scenes.csv'))
    choices=choose(root)
    require(csv_bytes(choices)==(root/'second_choice.csv').read_bytes(),'Incorrect historical choice')
    picked={r['model']:r['rule'] for r in choices if r['chosen']}
    ranks=list(read(root,'second_ranks.csv.gz'))
    hands=read(root,'second_hand.csv.gz')
    require(len(scenes)==768 and len(ranks)==4608,'Complete lists')
    pools=[]
    for key in MODELS:
        block=[r for r in ranks if r['model']==key]
        require([b['uid'] for b in block]==[s['uid'] for s in scenes],'Row identities')
        matrix=np.empty((768,32))
        for i,s in enumerate(scenes):
            for j,w in enumerate(PEOPLE):
                r=next(hands)
                require((r['uid'],r['model'],r['writer'])==(s['uid'],key,w),'Hand response identity')
                matrix[i,j]=float(r['h'])
        require(np.isfinite(matrix).all(),'Nonfinite responses')
        p=eligible(key,scenes,PEOPLE,block,matrix)
        # An integer rank per distinct (flag group, blank margin) preserves exact ties.
        pairs=list(zip(p['p']>=0,p['b']))
        order={v:i for i,v in enumerate(sorted(set(pairs)))}
        p['tier']=np.array([order[v] for v in pairs])
        p['pick']=picked[key]
        pools.append(p)
    require(next(hands,None) is None,'Unexpected hand score')
    return scenes,pools


def points(pool):
    estimates,first,_=specific(pool,sizes=(32,))
    rec={q['rule']:q for q in estimates}
    hand=pool['hand']
    count=(hand<0).sum(1)
    n=len(hand)
    k=(n+4)//5
    total=int(count.sum())
    tier=split(pool['tier'],k*32,32)
    sources={r:(r if r!='pick' else pool['pick']) for r in RULES}
    rows=[]
    for r,t in sources.items():
        if t=='tier':
            hits=float(tier@count)
        else:
            hits=rec[t]['expected_hits']
        prints=n if t in ('print','tier') else 0
        rows.append(dict(model=pool['key'],rule=r,applied=t,n=n,k=k,print_calls=prints,
                         hand_calls=n+32*k-prints,calls=n+32*k,hits=hits,
                         failures=total,recall=hits/total))
    return rows,first


def summarize(rows):
    out=[]
    for t in RULES:
        group=[r for r in rows if r['rule']==t]
        require(len(group)==6,'Model count')
        hits=math.fsum(x['hits'] for x in group)
        total=sum(x['failures'] for x in group)
        out.append(dict(rule=t,calls=sum(x['calls'] for x in group),hits=hits,failures=total,
                        mean=math.fsum(r['recall'] for r in group)/len(group),pooled=hits/total))
    return out


def draw(pool,ids,mass):
    """Recompute the entire quota and the expected yield for every multiplicity vector."""
    hand=pool['hand']
    y=(hand<0).astype(np.int64)
    f=y.sum(1)
    n=mass@np.bincount(ids,minlength=mass.shape[1])
    k=(n+4)//5
    den=mass@np.bincount(ids,weights=f,minlength=mass.shape[1]).astype(np.int64)
    require((n+32*k<=32*n).all(),'Insufficient photographs')
    hits={}
    for t in ['blank','print','tier']:
        slots=(n+32*k) if t=='blank' else 32*k
        hits[t]=locate(pool['b' if t=='blank' else 'p' if t=='print' else 'tier'],f,ids,mass,slots,32)
    # Across possible first writers every failure is a first-stage hit exactly once.
    first=den.astype(float)
    for j in range(32):
        first+=locate(hand[:,j],f-y[:,j],ids,mass,32*k,31)
    hits['first']=first/32
    hits['pick']=hits[pool['pick']]
    return n,k,den,np.column_stack([hits[t] for t in RULES])


def sampling(scenes,pools,overall):
    result,transcript=[],[]
    for axis,seed in AXES.items():
        labels=sorted({s[axis] for s in scenes})
        m=len(labels)
        rng=np.random.Generator(np.random.PCG64(seed))
        mass=rng.multinomial(m,np.ones(m)/m,size=DRAWS)
        sets=[]
        for pool in pools:
            ids=np.array([labels.index(s[axis]) for s in pool['scenes']])
            sets.append(draw(pool,ids,mass))
        failures=np.stack([x[2] for x in sets])
        hits=np.stack([x[3] for x in sets])
        keep=(failures>0).all(axis=0)
        require(keep.any(),'No usable draws')
        mean=(hits[:,keep]/failures[:,keep,None]).mean(0)
        pooled=hits[:,keep].sum(0)/failures[:,keep].sum(0)[:,None]
        for index,(weights,valid) in enumerate(zip(mass,keep)):
            record=dict(axis=axis,draw=index,counts=' '.join(map(str,weights)),valid=int(valid))
            for model,(n,k,den,out) in zip(MODELS,sets):
                for name,values in zip(('n','k','f'),(n,k,den)):
                    record[model+'_'+name]=int(values[index])
                for j,rule in enumerate(RULES):
                    record[model+'_'+rule]=float(out[index,j])
            transcript.append(record)
        for mode,values in [('mean',mean),('pooled',pooled)]:
            for a,b in CONTRASTS:
                i,j=RULES.index(a),RULES.index(b)
                delta=values[:,i]-values[:,j]
                lo,hi=np.quantile(delta,[.025,.975],method='linear')
                result.append(dict(averaging=mode,axis=axis,left=a,right=b,clusters=m,draws=DRAWS,
                                   omitted=int(sum(~keep)),estimate=overall[i][mode]-overall[j][mode],
                                   low=float(lo),high=float(hi)))
    return result,transcript


def main(root):
    scenes,pools=load(root)
    rows,first=[],[]
    for pool in pools:
        stats,refs=points(pool)
        rows.extend(stats)
        first.extend(refs)
        print(pool['key'],pool['pick'],stats[0]['failures'],*(f"{100*x['recall']:.2f}" for x in stats))
    overall=summarize(rows)
    intervals,draws=sampling(scenes,pools,overall)
    for key,items in [('policies',rows),('first',first),('overall',overall),('intervals',intervals)]:
        (root/('second_'+key+'.csv')).write_bytes(csv_bytes(items))
    write_rows(draws,root/'second_draws.csv.gz')
    for q in overall:
        print(q)
    print(len(intervals),'intervals,',len(draws),'draws')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path('results'))
    main(parser.parse_args().results)

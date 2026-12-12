"""Tables for the live comparison and disjoint panel."""
import argparse
from pathlib import Path
import tables as t

SINGLE=('direct','blank','partial','full')
MANY=('blank','first','print','tier')
MODELS=t.PANELS[0][1]
LONG={'scam':'SCAM','rta':'RTA','second':'32 writers'}


def table(rows):
    return [t.row(row) if row is not None else r'\midrule' for row in rows]


def timing():
    summary=t.read('direct_summary').set_index(['setting','rule'])
    raw=t.read('direct_trials')
    rows=[]
    for key in LONG:
        if rows:
            rows.append(None)
        for j,m in enumerate(MANY if key=='second' else SINGLE):
            s=summary.loc[key,m]
            q=raw[(raw.setting==key)&(raw.rule==m)].sort_values('trial')
            assert len(q)==4 and q.batches.nunique()==q.calls.nunique()==1
            hits=[str(n) for n in q.hits]
            rows.append([LONG[key] if not j else '',m.title(),int(s.rank_calls),int(s.review_calls),int(s.calls),
                         int(s.batches),', '.join(hits) if len(set(hits))>1 else hits[0],
                         *[f"{v/1e9:.2f}" for v in q.total_ns],t.em(f"{s['median']:.2f}")])
    t.dump('direct',table(rows))


def signed(x):
    return f'${x*100:+.2f}$'


def compare():
    choices=t.read('second_choice').set_index(['model','rule'])
    rows=[]
    for m in MODELS:
        chosen=[q for q in MANY if choices.loc[m,q].chosen==1]
        select,=chosen
        values=[t.pct(choices.loc[m,tactic]['mean'],2) for tactic in MANY]
        rows.append([t.DISPLAY[m],*values,select.title()])
    t.dump('advance',table(rows))
    data=t.read('second_policies').set_index(['model','rule'])
    overall=t.read('second_overall').set_index('rule')
    names=(*MANY,'pick')
    rows=[]
    for m in MODELS:
        z=data.loc[m,'pick']
        rows.append([t.DISPLAY[m],int(z.n),int(z.k),f'{z.calls:.0f}',int(z.failures),
                     *[f'{data.loc[m,q].hits:,.2f}' for q in names]])
    z=overall.loc['pick']
    rows.append(None)
    rows.append(['Total','','',f'{z.calls:,.0f}',f'{z.failures:,.0f}',*[f'{overall.loc[q].hits:,.2f}' for q in names]])
    t.dump('secondhits',table(rows))
    first=t.read('second_first')
    rows=[]
    for m in MODELS:
        ref=first[first.model==m]
        assert len(ref)==32
        r=data.loc[m]
        rows.append([t.DISPLAY[m],r.loc['pick'].applied.title(),*[t.pct(r.loc[j].recall,2) for j in names],
                     signed(r.loc['pick'].recall-r.loc['print'].recall),
                     t.pct(ref.recall.min(),2),t.pct(ref.recall.max(),2)])
    rows.append(None)
    for key in ('mean','pooled'):
        rows.append([key.title(),'',*[t.pct(overall.loc[j,key],2) for j in names],
                     signed(overall.loc['pick',key]-overall.loc['print',key]),'',''])
    t.dump('secondrecall',table(rows))
    intervals=t.read('second_intervals').set_index(['averaging','axis','left','right'])
    rows=[]
    for a in ('pick','print'):
        if rows:
            rows.append(None)
        for b in MANY:
            if b==a:
                continue
            row=[a.title()+' $-$ '+b.title()]
            for avg in ['mean','pooled']:
                row.append(signed(overall.loc[a,avg]-overall.loc[b,avg]))
                for axis in ('object','word'):
                    r=intervals.loc[avg,axis,a,b]
                    row.append('$['+f'{100*r.low:.2f},{100*r.high:.2f}'+']$')
            rows.append(row)
    t.dump('secondcontrast',table(rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path('results'))
    parser.add_argument('--out',type=Path,default=Path('paper/tables'))
    args=parser.parse_args()
    t.RES,t.OUT=args.results,args.out
    timing()
    compare()

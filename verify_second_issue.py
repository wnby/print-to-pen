"""Reconstruct priorities directly from the blank and print margins."""
import csv
import gzip
import hashlib
import json
import math
from bisect import bisect_left, bisect_right
from pathlib import Path


def verify(root):
    rec = json.loads((root/'second_issue.json').read_bytes())
    for name, sha in {**rec['design'],'second_views.csv':rec['second_views.csv'],
                      'second_ranks.csv.gz':rec['ranks_sha256']}.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha
    def read(name):
        with (root/name).open(encoding='utf8') as f:
            return list(csv.DictReader(f))
    names = [q['uid'] for q in read('second_scenes.csv')]
    assert names == [q['uid'] for q in read('second_views.csv')] == [f'cp_{i:04d}' for i in range(1,769)]
    models = 'b32 b16 l14 laion siglip siglip2'.split()
    assert list(rec['runs'])==models
    with gzip.open(root/'second_ranks.csv.gz','rt',encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==4608
    for key in models:
        sub=[r for r in rows if r['model']==key]
        assert [r['uid'] for r in sub]==names
        pairs=[(float(r['b']),float(r['p'])) for r in sub]
        n=sum(b>0 for b,p in pairs)
        k=math.ceil(n/5)
        def scores(b,p):
            return {'print':p,'blank':b,'flag':p>=0,'tier':(p>=0,b)}
        ordering={t:sorted(scores(b,p)[t] for b,p in pairs if b>0) for t in scores(0,0)}
        for r,(b,p) in zip(sub,pairs):
            assert math.isfinite(b) and math.isfinite(p) and int(r['eligible'])==(b>0)
            assert (int(r['n']),int(r['k']))==(n,k)
            for t,v in scores(b,p).items():
                left,right=bisect_left(ordering[t],v),bisect_right(ordering[t],v)
                assert r[t+'_rank']==(str(1+left) if b>0 else '')
                w=min(1,max(0,(k-left)/(right-left))) if b>0 else 0
                assert float(r[t+'_weight'])==w
        print(key,n,k)
    print('All 18,432 ranks and inclusion weights agree.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run with assertions enabled')
    verify(Path(__file__).resolve().parent/'results')

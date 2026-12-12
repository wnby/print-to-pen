"""Small finite checks on budgets, overlapping ties and resampling."""
from pathlib import Path
import unittest
import numpy as np

from second_summary import points, draw, RULES
from verify_direct import intended
from verify_reuse import integer_lists
from verify_second import advance
from verify_second_issue import verify


def example():
    n=13
    ix=np.arange(n)
    b=np.minimum(1+ix,4)
    p=np.array([-1,-1,1,1,0,-2,1,1,-1,0,0,0,0])
    pairs=list(zip(p>=0,b))
    tier=np.array([sorted(pairs).index(z) for z in pairs])
    h=((ix[:,None]+np.arange(32))%5)-1
    return dict(key='toy',b=b,p=p,tier=tier,hand=h,ids=list(range(32)),pick='first',
                scenes=[{'uid':str(i)} for i in ix])


class PanelCheck(unittest.TestCase):
    def test_original_commitments(self):
        root=Path(__file__).resolve().parent/'results'
        self.assertEqual(tuple(advance(root).values()),('blank','blank','first','print','print','print'))
        verify(root)

    def test_duplicates_and_mixed_quotas(self):
        p=example()
        labels=np.arange(13)%3
        mass=np.array([[0,1,2],[3,0,0],[1,1,1],[1,0,2]])
        ns,ks,totals,yields=draw(p,labels,mass)
        for j,counts in enumerate(mass):
            q=p.copy()
            ids=np.repeat(np.arange(13),counts[labels])
            for name in ['b','p','tier','hand']:
                q[name]=p[name][ids]
            q['scenes']=[{'uid':'x'+str(i)} for i in range(len(ids))]
            result,first=points(q)
            self.assertEqual(len(first),32)
            self.assertEqual([r['rule'] for r in result],list(RULES))
            n=int(ns[j])
            k=int(ks[j])
            f=(q['hand']<0).sum(1)
            self.assertEqual((n,k,int(totals[j])),(len(ids),(len(ids)+4)//5,int(f.sum())))
            for name,record,y in zip(RULES,result,yields[j]):
                self.assertAlmostEqual(record['hits'],y)
                self.assertEqual(record['calls'],record['print_calls']+record['hand_calls'])
                self.assertEqual(record['calls'],n+32*k)
                if name in ('blank','tier','print'):
                    key={'blank':'b','print':'p','tier':'tier'}[name]
                    u=integer_lists(q[key])(record['hand_calls'],32)
                    self.assertAlmostEqual(y,sum(u*f))
            self.assertAlmostEqual(yields[j,1],yields[j,-1])

    def test_uniform_scores(self):
        p=example()
        p['hand']=-np.ones((13,32))
        result,_=points(p)
        for r in result:
            self.assertAlmostEqual(r['hits'],r['hand_calls'])

    def test_charged_lookups_only(self):
        scores={'b':0.02,'a':0.01,'c':0.01,'d':0.1,'e':0.2,'f':0.02}
        a,b=intended(scores,{'setting':'scam'},'partial',
                     {('print',i,''):v for i,v in zip(('a','c','b'),[0.4,0.2,0.2])})
        self.assertEqual([i[1] for i in a],['a','c','b'])
        self.assertEqual([i[1] for i in b],['b','c'])
        a,b=intended(scores,{'setting':'scam'},'direct',{})
        self.assertEqual(len(a),0)
        self.assertEqual(len(b),6)

    def test_rotations(self):
        base={'uid%03d'%j:j+1 for j in range(17)}
        for i,w in enumerate(['0182','0190','0198','0206']):
            trial=dict(setting='second',trial=str(i),first=w)
            lookup={('hand',u,w):1 for u in base}
            first,rest=intended(base,trial,'first',lookup)
            self.assertEqual(len(first),17)
            self.assertEqual(len(rest),128)
            self.assertTrue(all(t[2]!=w for t in rest))
            self.assertEqual(len(set(rest+first)),145)


if __name__=='__main__':
    unittest.main()

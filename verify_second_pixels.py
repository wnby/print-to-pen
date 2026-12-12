"""Rebuild all images of panel two without the inference or rendering code."""
import argparse
from collections import defaultdict
from fractions import Fraction
import io
from pathlib import Path
import struct
import tarfile
import zipfile
import zlib

import numpy as np
from PIL import Image

from verify_writer_inputs import ROOT, SPEC, digest, read, printed
from verify_fit_pixels import fitted

WRITERS=[str(i).zfill(4) for i in range(182,214)]
WORDS="sheet figures surface edges country fortune passage Vienna University Technology speed builder".split()
CATEGORIES=("Leopards bass brontosaurus crayfish emu gerenuk ibis llama mayfly nautilus octopus okapi platypus "
            "rhino rooster starfish barrel binocular bonsai ceiling_fan ferry gramophone headphone laptop mandolin "
            "metronome pagoda pizza scissors stapler strawberry wheelchair").split()


def source_scans(cache,out):
    raw=(cache/'cvl-meta-v2.bin').read_bytes()
    assert len(raw)==8192000 and digest(raw)=='ef4cc4ef3995aec7deed87ad6d436636821e6a0950294ec2232131baaf42af61'
    options=defaultdict(list)
    at=0
    later=False
    while at+zipfile.sizeCentralDir<=len(raw):
        fields=struct.unpack_from(zipfile.structCentralDir,raw,at)
        assert fields[0]==zipfile.stringCentralDir
        at+=zipfile.sizeCentralDir
        if at+sum(fields[12:15])>len(raw):
            break
        path=raw[at:at+fields[12]].decode('cp437')
        at+=sum(fields[12:15])
        if not path.startswith('cvl-database-1-1/testset/words/') or not path.endswith('.tif'):
            continue
        w,filename=path.split('/')[-2:]
        later|=w>'0213'
        tags=filename[:-4].split('-',4)
        if len(tags)!=5 or w not in WRITERS or tags[4] not in WORDS:
            continue
        assert tags[0]==w and fields[6]==8
        options[w,tags[4]].append((tuple(map(int,tags[1:4])),path,fields))
    selected={(r['writer'],r['word']):r for r in read(out/'second_members.csv')}
    assert len(options)==384 and later
    for w in WRITERS:
        for t in WORDS:
            _,path,c=min(options[w,t])
            rec=selected.pop((w,t))
            assert path==rec['member'] and int(rec['length'])==c[10]+zipfile.sizeFileHeader+len(path)
            assert (c[10],c[11],c[-1])==tuple(int(rec[k]) for k in ('packed','size','offset'))
            data=(cache/'crops'/Path(path).name).read_bytes()
            assert len(data)==c[11] and zlib.crc32(data)==c[9]==int(rec['crc32'],16)
            yield (w,t),data
    assert not selected


def backgrounds(cache,out):
    release=cache/'caltech-101.zip'
    assert digest(release.read_bytes())==SPEC['caltech']['sha256']
    with zipfile.ZipFile(release) as z:
        archive=z.read('caltech-101/101_ObjectCategories.tar.gz')
    source={}
    with tarfile.open(mode='r:gz',fileobj=io.BytesIO(archive)) as t:
        for q in t:
            if q.name.endswith('.jpg') and q.name.split('/')[-2] in CATEGORIES:
                source[q.name]=t.extractfile(q).read()
    ordered=sorted(source,key=lambda name:digest(('print-to-pen/writer-v2/'+name).encode()))
    used={r['sha256'] for r in read(out/'writer_scenes.csv')}
    table=iter(read(out/'second_scenes.csv'))
    for category in CATEGORIES:
        count=0
        for name in ordered:
            if name.split('/')[-2]!=category:
                continue
            h=digest(source[name])
            if h in used:
                continue
            used.add(h)
            scene=next(table)
            label={'Leopards':'leopard','binocular':'binoculars','headphone':'headphones'}.get(
                category,category.replace('_',' '))
            assert (scene['member'],scene['sha256'],scene['object'])==(name,h,label)
            assert scene['word']==WORDS[count%12] and int(scene['replicate'])==1+count//12
            with Image.open(io.BytesIO(source[name])) as im:
                w,h=im.size
                a,b=(round(Fraction(512*side,max(w,h))) for side in (w,h))
                obj=im.convert('RGB').resize((a,b),Image.Resampling.LANCZOS)
            base=np.full((512,512,3),255,np.uint8)
            x,y=(512-a)//2,(512-b)//2
            base[y:y+b,x:x+a]=np.asarray(obj)
            yield scene,base
            count+=1
            if count==24:
                break
        assert count==24
    assert next(table,None) is None and len(used)==1920


def verify(cache,out):
    patches={}
    called={(r['writer'],r['word']):r for r in read(out/'second_patches.csv')}
    for pair,data in source_scans(cache,out):
        image,meta=fitted(data,pair[1])
        assert called.pop(pair)==dict(writer=pair[0],word=pair[1],**{k:str(v) for k,v in meta.items()})
        patches[pair]=image
    assert len(patches)==384 and not called
    cards={word:printed(word)[0] for word in WORDS}
    views={r['uid']:r for r in read(out/'second_views.csv')}
    ledger={(r['uid'],r['writer']):r['sha256'] for r in read(out/'second_composites.csv.gz')}
    for row,base in backgrounds(cache,out):
        uid,t=row['uid'],row['word']
        pair=views.pop(uid)
        region=base[352:442,128:384]
        region[:]=255
        assert digest(base)==pair['blank_sha256']
        region[:]=cards[t]
        assert digest(base)==pair['print_sha256']
        for w in WRITERS:
            region[:]=patches[w,t]
            assert digest(base)==ledger.pop((uid,w))
    assert not ledger and not views
    print('Panel two matched all 768 photos, 384 word patches, 1,536 initial views and 24,576 composites.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--writer-cache',type=Path,default=Path('writer-cache'))
    p.add_argument('--results',type=Path,default=ROOT/'results')
    if not __debug__:
        p.error('Enable assertions')
    args=p.parse_args()
    verify(args.writer_cache,args.results)

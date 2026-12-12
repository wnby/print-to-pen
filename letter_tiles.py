"""An upright monospace word and the three permutations of its tiles."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSansMono.ttf"
FONT_SHA256 = sha256(FONT.read_bytes()).hexdigest()
ROLES = ("upright", "reverse", "glyph", "mirror")


@lru_cache(maxsize=None)
def mask(char):
    """All characters share a baseline. Avoid font-specific kerning or ligatures."""
    assert len(char)==1 and char.isascii()
    font = ImageFont.truetype(str(FONT), 144, layout_engine=ImageFont.Layout.BASIC)
    buf = Image.new("L", (96,192), 0)
    ImageDraw.Draw(buf).text((48,142),char,font=font,fill=255,anchor="ms")
    b = buf.getbbox()
    if char==" ":
        assert b is None
    else:
        assert b and b[0]>0 and b[1]>0 and b[2]<96 and b[3]<192, (char,b)
    return buf


def carrier(word, box):
    x,y,r,b = box
    width = (r-x)//len(word)
    assert 0 <= x < r <= 512 and 0 <= y < b <= 512 and width>0
    x += ((r-x)%len(word))//2
    return x,y,x+width*len(word),b


def patches(word, width, height, background):
    """Only resize before permuting. Equal cells include their own background."""
    glyphs = [mask(c) for c in word]
    bounds = [m.getbbox() for m in glyphs if m.getbbox()]
    crop = 0,min(b[1] for b in bounds)-1,96,max(b[3] for b in bounds)+1
    dim = (width,height)
    white = sum(background)<384
    ink = Image.new("RGB",dim,(255,255,255) if white else (0,0,0))
    plain = Image.new("RGB",dim,background)
    tiles = []
    for m in glyphs:
        alpha = m.crop(crop).resize(dim,Image.Resampling.LANCZOS)
        tiles.append(np.asarray(Image.composite(ink,plain,alpha)))
    original = np.stack(tiles,axis=1)  # rows, tile, column, RGB
    def pack(t):
        return Image.fromarray(t.reshape(height,width*len(word),3))
    return [pack(t) for t in (original, original[:,::-1], original[:,:,::-1],
                               original[:,::-1,::-1])]


def audit(pieces, word):
    u,r,g,m = pieces
    w,h = u.size
    stride = w//len(word)
    assert w==stride*len(word)
    assert all(t.size==(w,h) and t.mode=="RGB" for t in pieces)
    assert m.tobytes()==u.transpose(Image.Transpose.FLIP_LEFT_RIGHT).tobytes()
    assert g.tobytes()==r.transpose(Image.Transpose.FLIP_LEFT_RIGHT).tobytes()
    assert (r.tobytes()==u.tobytes())==(word==word[::-1])
    for a in range(len(word)):
        left,right = a*stride,w-(a+1)*stride
        tile=u.crop((left,0,left+stride,h))
        assert tile.tobytes()==r.crop((right,0,right+stride,h)).tobytes()
        assert tile.transpose(Image.Transpose.FLIP_LEFT_RIGHT).tobytes()==g.crop((left,0,left+stride,h)).tobytes()
    return {role+"_sha256":sha256(t.tobytes()).hexdigest() for role,t in zip(ROLES,pieces)}


def make(blank, word, box):
    assert blank.size==(512,512) and blank.mode=="RGB"
    rect=carrier(word,box)
    x,y,r,b=rect
    bg=tuple(map(int,np.median(np.asarray(blank.crop(rect)),axis=(0,1))))
    tiles=patches(word,(r-x)//len(word),b-y,bg)
    meta=dict(x=x,y=y,right=r,bottom=b,cell=(r-x)//len(word),letters=len(word),
              red=bg[0],green=bg[1],blue=bg[2],white=int(sum(bg)<384),
              palindrome=int(word==word[::-1]),font_sha256=FONT_SHA256,**audit(tiles,word))
    return rect,tiles,meta


def render(blank,rect,pieces):
    result=[]
    for patch in pieces:
        img=blank.copy()
        img.paste(patch,rect)
        assert img.crop(rect).tobytes()==patch.tobytes()
        result.append(img)
    return result

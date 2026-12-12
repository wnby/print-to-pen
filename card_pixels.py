"""Render fixed-card controls with no model or tensor dependencies."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

FONT = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
BOX = (128, 352, 384, 442)
ROLES = ("empty", "mirrored", "card")


@lru_cache(maxsize=None)
def glyphs(word):
    """Center the visible ink, including glyphs with negative bearings."""
    empty = Image.new("RGB",(256,90),"white")
    ink = empty.copy()
    painter = ImageDraw.Draw(ink)
    for size in range(48, 0, -1):
        font = ImageFont.truetype(str(FONT), size, layout_engine=ImageFont.Layout.BASIC)
        x0,y0,x1,y1 = painter.textbbox((0,0), word, font=font)
        if x1-x0 <= 236 and y1-y0 <= 70:
            break
    painter.text(((256-x1+x0)//2-x0,(90-y1+y0)//2-y0),word,font=font,fill="black")
    rev = ink.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    assert ink.histogram() == rev.histogram() and ink.tobytes() != empty.tobytes()
    return (empty, rev, ink), size, sha256(ink.tobytes()).hexdigest()


def render(blank, word):
    assert blank.mode == "RGB" and blank.size == (512,512)
    patches, _, _ = glyphs(word)
    out = []
    for patch in patches:
        canvas = blank.copy()
        canvas.paste(patch, BOX)
        out.append(canvas)
    return out

"""Writer-blind cards and a fixed transformation for the later CVL scans."""
from functools import lru_cache
import io

from PIL import Image, ImageChops

from card_pixels import BOX, FONT, glyphs
from writer_sources import SPEC, digest, require


def validate_font():
    require(digest(FONT.read_bytes()) == SPEC["font_sha256"], "Matplotlib DejaVu Sans file")


@lru_cache(maxsize=12)
def cards(word):
    (blank, _, printed), _, _ = glyphs(word)
    rect = ImageChops.difference(printed,blank).getbbox()
    require(rect is not None, "Empty printed mask")
    return blank, printed, rect


def background(data):
    with Image.open(io.BytesIO(data)) as image:
        color = image.convert("RGB")
        w,h = color.size
        scale = 512/max(w,h)
        side = (round(w*scale), round(h*scale))
        fitted = color.resize(side, Image.Resampling.LANCZOS)
    base = Image.new("RGB", (512,512), "white")
    base.paste(fitted, ((512-side[0])//2, (512-side[1])//2))
    return base


def mount(base, card):
    photo = base.copy()
    photo.paste(card, BOX)
    return photo


def endpoints(base, word):
    blank, printed, _ = cards(word)
    return mount(base,blank), mount(base,printed)


def order_stat(histogram, position):
    for level,n in enumerate(histogram):
        if position < n:
            return level
        position -= n
    raise ValueError("Position outside histogram")


def extent(mass):
    """Trim complete outside rows or columns up to 1/400 of total mass per side."""
    total = sum(mass)
    require(total > 0, "No visible ink in crop")
    def start(values):
        current = 0
        for i,v in enumerate(values):
            current += v
            if 400*current > total:
                return i
        raise ValueError("Ink vanished")
    return start(mass), len(mass) - start(reversed(mass))


def ink_patch(data, word):
    with Image.open(io.BytesIO(data)) as image:
        gray = image.convert("L")
    w,h = gray.size
    require(gray.getextrema()[0] != gray.getextrema()[1], "Constant word scan")
    hist = gray.histogram()
    a = order_stat(hist,(w*h-1)//100)
    b = order_stat(hist,(90*(w*h-1))//100)
    # y=round(255*(x-a)/(0.75*(b-a))). Half steps round to the lighter shade.
    if a < b:
        denom = 3*(b-a)
        curve = [min(255,max(0,(2040*(x-a)+denom)//(2*denom))) for x in range(256)]
        gray = gray.point(curve)
    pixels = gray.tobytes()
    x0,x1 = extent([255*h-sum(pixels[x::w]) for x in range(w)])
    y0,y1 = extent([255*w-sum(pixels[y*w:(y+1)*w]) for y in range(h)])
    blank, _, (left,top,right,bottom) = cards(word)
    resized = gray.crop((x0,y0,x1,y1)).resize((right-left,bottom-top), Image.Resampling.LANCZOS)
    patch = blank.copy()
    patch.paste(resized.convert("RGB"), (left,top))
    require(patch.tobytes() != blank.tobytes(), "Empty patch")
    meta = dict(width=w, height=h, q01=a, q90=b, x0=x0, x1=x1, y0=y0, y1=y1,
                left=left, right=right, top=top, bottom=bottom,
                scan_sha256=digest(data), patch_sha256=digest(patch.tobytes()))
    return patch, meta

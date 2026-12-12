"""Construct matched controls by copying one rectangle without resampling."""
from hashlib import sha256
from PIL import Image, ImageChops
import numpy as np

ROLES = ("aligned", "flipped", "moved", "background")


def extract(blank, printed):
    """Determine geometry from the paired inputs, ignoring handwritten images."""
    assert blank.mode == printed.mode == "RGB" and blank.size == printed.size == (512,512)
    diff = ImageChops.difference(blank, printed)
    a,b,c,d = diff.point([0 if i<12 else 255 for i in range(256)]*3).getbbox()
    src = max(0,a-2),max(0,b-2),min(512,c+2),min(512,d+2)
    x0,y0,x1,y1 = src
    dst = (512-x1,512-y1,512-x0,512-y0)
    patch = printed.crop(src)
    total = int(np.asarray(diff).sum())
    inside = int(np.asarray(diff.crop(src)).sum())
    ow = max(0,min(x1,dst[2])-max(x0,dst[0]))
    oh = max(0,min(y1,dst[3])-max(y0,dst[1]))
    info = dict(x0=x0,y0=y0,x1=x1,y1=y1,dx=dst[0]-x0,dy=dst[1]-y0,
                overlap_pixels=ow*oh,inside_l1=inside,total_l1=total,
                patch_sha256=sha256(patch.tobytes()).hexdigest())
    return src,dst,patch,info


def render(blank, src, dst, ink):
    """Paste aligned, mirrored, moved and background patches onto fresh blanks."""
    images=[]
    for pixels, box in [(ink,src),(ink.transpose(Image.Transpose.FLIP_LEFT_RIGHT),src),
                        (ink,dst),(blank.crop(src),dst)]:
        canvas=blank.copy()
        canvas.paste(pixels,box)
        assert canvas.crop(box).tobytes()==pixels.tobytes()
        images.append(canvas)
    return images

"""Center the same contrast-adjusted crop inside its original print rectangle."""
import io
from PIL import Image

from writer_pixels import cards, ink_patch, mount
from writer_sources import digest, require


def rectangle(scan, area):
    """Maximize a common scale. Use exact integer tests and half-up rounding."""
    a,b = scan
    left,top,right,bottom = area
    w,h = right-left, bottom-top
    require(min(a,b,w,h)>0, "Dimensions must be positive")
    if w*b <= h*a:
        x,y = w,max(1,(2*b*w+a)//(2*a))
    else:
        x,y = max(1,(2*a*h+b)//(2*b)),h
    l,t = left+(w-x)//2, top+(h-y)//2
    return l,t,l+x,t+y


def fit_patch(data, word):
    """Use the primary crop coordinates before any stretching took place."""
    box,meta = ink_patch(data,word)
    blank,_,area = cards(word)
    low,high = meta["q01"],meta["q90"]
    with Image.open(io.BytesIO(data)) as im:
        raw = im.convert("L")
    sub = raw.crop(tuple(meta[k] for k in ("x0","y0","x1","y1")))
    if high>low:
        den = high-low
        values = [min(255,max(0,(680*(i-low)+den)//(2*den))) for i in range(256)]
        sub = sub.point(values)
    sw,sh = sub.size
    u,v,r,s = area
    l,t,m,n = rectangle((sw,sh),area)
    resized = sub.resize((m-l,n-t),Image.Resampling.LANCZOS)
    patch = blank.copy()
    patch.paste(resized.convert("RGB"),(l,t))
    require(patch.tobytes()!=blank.tobytes(),"No ink in Fit")
    same = patch.tobytes()==box.tobytes()
    require((l,t,m,n)!=area or same,"Matched rectangles should give identical inputs")
    return patch,dict(scan_sha256=meta["scan_sha256"],box_sha256=meta["patch_sha256"],
                      patch_sha256=digest(patch.tobytes()),scan_w=sw,scan_h=sh,
                      box_w=r-u,box_h=s-v,x=l,y=t,width=m-l,height=n-t,
                      stretch=(r-u)*sh/((s-v)*sw),area_fraction=(m-l)*(n-t)/((r-u)*(s-v)),
                      identical=int(same))


def render(scenes, photos, crops, data, primary):
    cards_by_id,layout,images = {},[],[]
    writers = sorted(set(row["writer"] for row in crops))
    for row in crops:
        key = row["writer"],row["word"]
        patch,meta = fit_patch(data[key],key[1])
        original = primary[key]
        require(original["patch_sha256"]==meta["box_sha256"] and
                original["scan_sha256"]==meta["scan_sha256"], "Input differs from Box")
        cards_by_id[key] = patch
        layout.append(dict(writer=key[0],word=key[1],**meta))
    for scene,photo in zip(scenes,photos):
        for w in writers:
            image = mount(photo,cards_by_id[w,scene["word"]])
            images.append(dict(uid=scene["uid"],writer=w,sha256=digest(image.tobytes())))
    require((len(writers),len(layout),len(images))==(32,384,36864), "Incomplete panel")
    return cards_by_id,writers,layout,images

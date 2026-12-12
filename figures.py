"""Produce the figures. Photo examples use SCAM. The four word crops use CVL."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch
from matplotlib.ticker import PercentFormatter
from paired_data import load, rgb, MODELS

# Target dimensions are in print inches for the unmodified CVPR 2026 kit.
W = 6.875
C = (W - .3125) / 2
INK = "#162635"
BLUE, TEAL, ORANGE = "#155E98", "#00776C", "#C15014"
RED, GREY, LIGHT = "#9E363A", "#596979", "#D5DDE3"
PALE = "#EFF4F6"
NAMES = {"b32": "B/32", "b16": "B/16", "l14": "L/14", "laion": "LAION",
         "siglip": "SigLIP", "siglip2": "SigLIP 2",
         "rn50": "RN50", "dc32": "DataComp", "meta16": "MetaCLIP"}
DS = ("scam", "rta")
DSNAME = {"scam": "SCAM", "rta": "RTA-100-Triplet"}
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "axes.titleweight": "bold", "axes.titlepad": 6, "axes.linewidth": .6,
    "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": GREY,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 7.6, "ytick.labelsize": 7.6,
    "xtick.major.width": .55, "ytick.major.width": .55,
    "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "xtick.major.pad": 2.6, "ytick.major.pad": 2.6,
    "legend.frameon": False, "lines.solid_capstyle": "round", "pdf.fonttype": 42,
    "ps.fonttype": 42, "pdf.compression": 9, "axes.axisbelow": True,
    "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 420,
})


def read(name):
    return pd.read_csv(RES / (name + ".csv"), keep_default_na=False, float_precision="round_trip")


def bounds(f, x, y, w, h):
    width, height = f.get_size_inches()
    return [x/width, y/height, w/width, h/height]


def axes(f, x, y, w, h):
    return f.add_axes(bounds(f, x, y, w, h))


def txt(f, x, y, s, **opts):
    width, height = f.get_size_inches()
    style = dict(ha="center", va="center")
    style.update(opts)
    return f.text(x/width, y/height, s, **style)


def save(f, name):
    OUT.mkdir(exist_ok=True, parents=True)
    f.savefig(OUT / (name + ".pdf"), metadata={"Creator": "Print to Pen", "CreationDate": None})
    if QA is not None:
        QA.mkdir(exist_ok=True, parents=True)
        f.savefig(QA / (name + ".png"), dpi=195)
    plt.close(f)


def grid_data(key="b32"):
    raw = pd.read_csv(RES / f"grid_{key}.csv.gz", keep_default_na=False, float_precision="round_trip")
    data = raw[(raw.dataset == "scam") & (raw.b > 0)].copy()
    data["prank"] = data.p.rank().astype(int)
    data["brank"] = data.b.rank().astype(int)
    return data.set_index("uid")


def hero():
    ids = ["scam_0443", "scam_0772"]
    data = grid_data()
    examples = {p["uid"]: p for p in load(CACHE, "scam") if p["uid"] in ids}
    height = 2.665
    f = plt.figure(figsize=(W, height))
    w = .775
    h = w * 4/3
    for j, title in enumerate(("Blank", "Printed", "Handwritten")):
        txt(f, .012+w/2+j*(w+.041), height-.085, title, size=8.15, weight="bold")
    for i, uid in enumerate(ids):
        row = data.loc[uid]
        assert row.word == "signal" and row.p < 0 and (row.h < 0) == (i == 0)
        for j, (part, code) in enumerate(zip(["blank", "print", "hand"], ["b", "p", "h"])):
            left = .012+j*(w+.041)
            bottom = height-.207-h-i*1.233
            a = axes(f, left, bottom, w, h)
            pixels = np.asarray(rgb(examples[uid], part))
            # Display only. These two files use the same 64-pixel black side pads.
            a.imshow(pixels[:, 64:448], interpolation="lanczos")
            a.set_axis_off()
            right = row[code] > 0
            label = row.object if right else row.word
            txt(f, left + w/2, bottom-.081, label, size=8.2,
                color=INK if right else RED, weight="medium" if right else "bold")
    a = axes(f, 3.11, .442, 3.675, 1.983)
    a.set(xlim=(-1.0, 101.5), ylim=(-.101, .106), xticks=[0, 25, 50, 75, 100],
          yticks=[-.1, -.05, 0, .05, .1])
    a.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(
        lambda v, _: "0" if abs(v) < 1e-9 else f"{v:+.2f}".replace("-", "−")))
    a.set_xlabel("Printed text opacity (%)", labelpad=4)
    a.set_ylabel("Cosine margin (object − word)", labelpad=4)
    a.axhspan(-.101, 0, color="#FCF3EF", zorder=-2)
    a.grid(axis="y", color=LIGHT, lw=.45)
    a.axhline(0, color=GREY, lw=.8, ls=(0,(3, 2)))
    xs = np.arange(33)*100/32
    cols = ["b"] + [f"g{j:02d}" for j in range(1, 32)] + ["p"]
    for i, (uid, color, marker) in enumerate(zip(ids, [BLUE, ORANGE], ["o", "s"])):
        row = data.loc[uid]
        ys = row[cols].values.astype(float)
        flip = int(np.flatnonzero(ys < 0)[0])
        a.plot(xs, ys, color=color, lw=1.65, marker=marker, markersize=3.0,
               markevery=4, zorder=3)
        a.plot(xs[flip], ys[flip], marker=marker, ms=5.8, markeredgewidth=1.35,
               markeredgecolor=color, markerfacecolor="white", zorder=4)
        a.annotate(f"{xs[flip]:.1f}%", xy=(xs[flip], ys[flip]),
                   xytext=[(18, .014), (73, .036)][i], ha="left", fontsize=8.2,
                   color=color, weight="bold",
                   arrowprops=dict(arrowstyle="-", color=color, lw=.7, shrinkA=2, shrinkB=4))
        a.text(98, [-.063, -.031][i], f"{row.object.title()}   #{int(row.prank)}",
               ha="right", va="center", color=color, fontsize=8.3, weight="bold")
    a.text(99, .085, "Object wins", color=GREY, size=7.8, ha="right")
    a.text(2.5, -.087, "Word wins", color=RED, size=7.8, ha="left")
    save(f, "paired")


def budgets():
    whole = read("curve")
    whole = whole[(whole.prompt == "ensemble") & (whole["sample"] == "own")]
    f = plt.figure(figsize=(W, 2.64))
    handles = []
    styles = [("print", "Print margin", BLUE, "-", 1.96),
              ("flag_blank", "Flag + blank", "#854675", (0,(2.2,1.4)), 1.30),
              ("blank", "Blank margin", ORANGE, (0,(4, 1.8)), 1.45),
              ("flag", "Print flag", TEAL, (0,(4, 1.5, 1, 1.5)), 1.45),
              ("random", "Random", "#707E8A", (0,(1.4, 2.0)), 1.05)]
    for i, ds in enumerate(DS):
        a = axes(f, [.485, 3.856][i], .462, 2.86, 1.662)
        a.set(xlim=(0, 100), ylim=(0, 101), xticks=range(0, 101, 20), yticks=range(0, 101, 20))
        a.grid(axis="y", color=LIGHT, lw=.45)
        a.set_title(["(a)  SCAM", "(b)  RTA-100-Triplet"][i], pad=5)
        a.set_xlabel("Eligible cases reviewed (%)", labelpad=4)
        if i == 0:
            a.set_ylabel("Failure recall (%)", labelpad=4)
        a.axvline(20, color=GREY, lw=.75, ls=(0,(2.5, 2.5)))
        m = whole[whole.dataset == ds]
        cap = m.groupby("percent").ceiling.mean().values*100
        ceiling, = a.plot(np.arange(101), np.r_[0, cap], color="#86919D", lw=.95, alpha=.95,
                          linestyle=(0, (6, 1.5)), label="Ceiling", zorder=1)
        a.fill_between(np.arange(101), np.r_[0, cap], 101, color="#F0F3F6", zorder=-2)
        for j, (name, label, color, ls, width) in enumerate(styles):
            s = m[m.method == name].groupby("percent").recall.mean() * 100
            marker={"flag":"^","blank":"s","flag_blank":"D"}.get(name)
            line, = a.plot(np.arange(101), np.r_[0, s.values], label=label,
                           color=color, lw=width, linestyle=ls, zorder=6-j,
                           marker=marker, ms=4.05, mew=.53, mec="white",markevery=[10,25,40,60,80])
            if i == 0:
                handles.append(line)
            if name in ("print", "blank"):
                v = s.loc[20]
                a.plot(20, v, color=color, marker=("o" if name == "print" else "s"),
                       ms=4.8, mec="white", mew=.65, zorder=8)
                x, y = (16.5, v+8) if name == "print" else (23.5, v-5.5)
                a.text(x, y, f"{v:.2f}", fontsize=8.0, weight="bold",
                       ha=("right" if name == "print" else "left"), color=color, zorder=9)
    f.legend(handles=handles + [ceiling], loc="upper center", ncol=6, bbox_to_anchor=(.508, 1.017),
             fontsize=7.8, columnspacing=1.08, handlelength=1.92, handletextpad=.43, borderpad=.2)
    save(f, "budget")


def order_limits():
    """The hindsight band and an actual equal-recall swap in the primary panel."""
    curves = read("ordering_curve")
    s = read("ordering").set_index(["dataset","model"]).loc["scam","b16"]
    assert s.found==s.lost and s.print_hits==s.tier_hits
    f = plt.figure(figsize=(W, 2.47))
    for i,ds in enumerate(DS):
        c = curves[curves.dataset==ds].groupby("percent").mean(numeric_only=True)*100
        a = axes(f,[.503,2.605][i],.51,1.824,1.47)
        a.set(xticks=[0,20,50,75,100],yticks=np.arange(0,101,25),xlim=(0,100),ylim=(0,101))
        a.set_title(["(a)  SCAM","(b)  RTA-100-Triplet"][i],pad=4)
        a.grid(axis="y",color=LIGHT,lw=.48)
        if i==0:
            a.set_ylabel("Failure recall (%)")
        else:
            a.tick_params(labelleft=False)
        a.set_xlabel("Cases reviewed (%)")
        t = c.index.to_numpy()
        band=a.fill_between(t,c.lower.to_numpy(),c.upper.to_numpy(),fc="#CEDCE4",ec="#78929E",
                            lw=.68,alpha=.93,label="Possible range")
        a.axvline(20,c=GREY,ls=(0,(2,2)),lw=.9)
        flag,=a.plot(t,c.flag,c=TEAL,ls=(0,(4,1.7)),lw=1.6,label="Uniform ties")
        pr,=a.plot(t,c["print"],c=BLUE,lw=1.8,label="Print margin")
        a.scatter([20,20],c.loc[20,["flag","print"]].values,c=[TEAL,BLUE],
                  s=16,zorder=3,ec="white",lw=.6)
    f.legend(handles=[band,flag,pr],ncol=3,loc="upper center",bbox_to_anchor=(2.46/W,1.012),
             fontsize=7.8,columnspacing=1.12,handlelength=1.6,handletextpad=.42)
    a = axes(f,5.41,.59,1.40,1.39)
    num = np.array([s.slots_changed,s.k-s.slots_changed,s.slots_changed],int)
    failures = np.array([s.lost,s.print_hits-s.found,s.found],int)
    x = np.arange(3)
    yes = a.bar(x,failures,width=.74,color=ORANGE,label="Failure")
    no = a.bar(x,num-failures,bottom=failures,width=.74,color="#DEE6EA",label="Correct")
    for i in x:
        a.text(i,failures[i]/2,str(failures[i]),va="center",ha="center",c="white",weight="bold")
        a.text(i,num[i]+1,str(num[i]),ha="center",va="bottom",weight="bold")
    a.set(xlim=(-.51,2.51),ylim=(0,num.max()+19),xticks=[],yticks=[])
    a.spines["left"].set_visible(False)
    txt(f,5.79,2.096,"(c)  B/16 on SCAM",weight="bold",fontsize=9)
    f.legend(handles=[yes,no],ncol=2,loc="upper center",bbox_to_anchor=(5.81/W,1.012),
             fontsize=7.8,columnspacing=1.03,handlelength=1.15,handletextpad=.36)
    for j,label in enumerate(("Flag + blank","Print margin")):
        y = -.129 - .155*j
        a.text(-.61,y,label,ha="right",va="center",size=7.8,transform=a.get_xaxis_transform())
        a.scatter(x,[y]*3,c=[INK if j<=z<=j+1 else LIGHT for z in x],
                  s=27,clip_on=False,transform=a.get_xaxis_transform(),zorder=4)
    a.plot([1,1],[-.129,-.284],lw=1.45,c=INK,transform=a.get_xaxis_transform(),clip_on=False)
    save(f,"ordering")


def matching():
    c = read("concordance")
    c = c[(c.prompt == "ensemble") & (c.width == .1)].copy()
    f = plt.figure(figsize=(C, 2.39))
    a = axes(f, .682, .454, 2.493, 1.645)
    a.set_xlim(.40, .994)
    a.set_ylim(-.63, 5.66)
    a.set_xticks([.4,.5, .6, .7, .8, .9], ["40","50","60","70","80","90"])
    a.set_yticks([5.12,4.12,3.12,1.88,.88,-.12], ["Any", "Word", "Object"] * 2)
    a.tick_params(axis="y", length=0, pad=3)
    a.set_xlabel("Correct order within pairs (%)", labelpad=3.3)
    a.spines["left"].set_visible(False)
    a.grid(axis="x", lw=.45, color=LIGHT)
    a.axvline(.5, lw=.7, color=GREY, ls=(0,(2,2)))
    a.axhline(2.5, color=LIGHT, lw=.75)
    for i, ds in enumerate(DS):
        txt(f, .065, 1.702 - .852*i, ["SCAM","RTA"][i], size=7.1,
            color=GREY, rotation=90, weight="bold")
        for j, group in enumerate(["any","word","object"]):
            y = (5.12 if i == 0 else 1.88) - j
            sub = c[(c.dataset == ds) & (c.hold == group)]
            if j<2:
                a.axhline(y-.50,lw=.38,color="#e5eaed")
            for h,(key,col,mk) in enumerate(zip(["blank","generic","print"], [ORANGE, GREY, BLUE], ["s","D","o"])):
                xs = sub[key].to_numpy()
                assert len(xs)==6
                yy = y+.235*(1-h)
                a.plot([min(xs),max(xs)],[yy,yy],lw=.77,color=col,alpha=.78)
                a.plot(xs, np.full(6,yy),marker="|",ms=3.7,mew=.72,ls="",color=col)
                a.plot(xs.mean(),yy,marker=mk,ms=5.1 if mk!="D" else 4.5,color=col,
                       mec="white",mew=.55,zorder=4)
    leg = [Line2D([],[], marker=m, ms=5, ls="", color=co, label=t)
           for m, co, t in zip(["s","D","o"],[ORANGE,GREY,BLUE],["Blank","Generic","Print"])]
    f.legend(handles=leg, ncol=3, loc="upper center", bbox_to_anchor=(.53, 1.019), fontsize=8.0,
             columnspacing=1.4, handlelength=.7, handletextpad=.45, borderpad=.1)
    save(f, "matched")


def worked_search():
    from opacity import select
    from grid_analysis import LEVELS
    data = grid_data()
    bits = data[LEVELS].to_numpy() < 0
    k = (len(data)+4)//5
    _, calls, tr = select(len(bits), k, lambda ids, j: bits[ids, j-1])
    assert (calls, k, len(tr)) == (2818, 227, 6)
    f = plt.figure(figsize=(C, 2.13))
    h = 2.034
    textcols = [.312, 2.348, 3.038]
    for x, label in zip([.284,1.307,2.32,3.04], ["Opacity", "Split", "Yes / asked", "Slots"]):
        txt(f, x, h, label, size=8.2, weight="bold")
    def line(x1,y1,x2,y2,c,lw):
        f.add_artist(Line2D([x1/C,x2/C],[y1/2.13,y2/2.13],lw=lw,color=c,transform=f.transFigure))
    line(.015,1.906,3.26,1.906,INK,.65)
    for i, (j, n, wins, quota) in enumerate(tr):
        y = 1.757 - i*.258
        s = f"{100*j/32:.3f}".rstrip("0").rstrip(".") + "%"
        txt(f, textcols[0]+.256, y, s, size=8.05, ha="right")
        txt(f, textcols[1]-.088, y, f"{wins:,}", size=8.25, ha="right",
            color=TEAL if wins < quota else BLUE, weight="bold")
        txt(f, textcols[1]-.045, y, "/", size=8, color=GREY)
        txt(f, textcols[1]+.003, y, f"{n:,}", size=8.25, ha="left")
        txt(f, textcols[2]+.123, y, f"{quota}", size=8.25, ha="right", weight="bold")
        x, width = .69, 1.215
        for frac, color in [(1,"#E1E6EB"), (wins/n,TEAL if wins < quota else BLUE)]:
            hashed = color==TEAL
            r = Rectangle(((x)/C,(y-.063)/2.13),width*frac/C,.126/2.13,
                transform=f.transFigure,facecolor=color,edgecolor="white" if hashed else "none",
                linewidth=0,hatch="////" if hashed else None)
            f.add_artist(r)
        cut = x+width*quota/n
        line(cut, y-.088, cut, y+.088, "white",2.5)
        line(cut, y-.088, cut, y+.088, INK,1.15)
    line(.015,.321,3.26,.321,INK,.6)
    for x, c, title in [(.17, BLUE, "Over quota"), (1.41, TEAL, "Fits"), (2.18, INK, "Slot limit")]:
        if c == INK:
            line(x,.081,x,.222,INK,1.35)
        else:
            f.add_artist(Rectangle(((x-.048)/C,.104/2.13),.096/C,.096/2.13,
                        transform=f.transFigure,facecolor=c,edgecolor="white" if c==TEAL else "none",
                        linewidth=0,hatch="////" if c==TEAL else None))
        txt(f, x+.085,.151,title,size=7.65,ha="left")
    save(f, "search")


def counterexample():
    from grid_analysis import LEVELS
    from opacity import bins, from_scores
    ids = ["scam_0660", "scam_0076"]
    data = grid_data()
    data["rank_bin"] = bins(data[LEVELS].to_numpy() < 0)
    data["selected"] = from_scores(data.rank_bin.to_numpy(), (len(data)+4)//5)
    examples = {d["uid"]: d for d in load(CACHE,"scam") if d["uid"] in ids}
    H = 1.975
    f = plt.figure(figsize=(C, H))
    xs = [.393,1.186,2.043,2.916]
    for i,label in enumerate(("Printed","Handwritten","Print rank","First flip")):
        txt(f,xs[i],H-.092,label,size=8.0,weight="bold")
    for i, uid in enumerate(ids):
        r = data.loc[uid]
        assert r.word == "honey" and (r.h < 0) == (i==0) and r.selected == i
        y = H-.551-.89*i
        for j, name in enumerate(("print","hand")):
            a = axes(f,xs[j]-.337,y-.337,.674,.674)
            pix = np.asarray(rgb(examples[uid], name))
            # Both crops are centered on the physical object and note.
            pix = pix[68:452,64:448] if i==0 else pix[24:488,24:488]
            a.imshow(pix,interpolation="lanczos")
            a.set_axis_off()
        txt(f,xs[0],y-.439,r.object.title(),weight="bold",size=8.1)
        txt(f,xs[1],y-.439,"Error" if i==0 else "Correct",size=8.1,
            color=RED if i==0 else INK,weight="bold")
        txt(f,xs[2],y+.089,f"#{int(r.prank)}",size=8.8,color=BLUE,weight="bold")
        first = (np.flatnonzero(r[LEVELS].values.astype(float)<0)[0]+1)
        assert r.rank_bin == first
        txt(f,xs[3],y+.089,f"{first*100/32:g}%",size=8.8,color=ORANGE,weight="bold")
        for k, include in enumerate((r.prank<=227,r.selected)):
            txt(f,xs[2+k],y-.112,"Review" if include else "Skip",size=8.2,
                color=BLUE if k==0 else ORANGE)
    save(f,"failure")


def sweep():
    curves = read("interpolation").query('prompt=="ensemble"')
    scores = read("macro").query('prompt=="ensemble" and sample=="own"')
    f = plt.figure(figsize=(W,2.22))
    for i,ds in enumerate(DS):
        a = axes(f, [.485,3.856][i], .445, 2.86,1.466)
        a.set(xlim=(-3,103),ylim=(42,64),xticks=(0,25,50,75,100),yticks=(45,50,55,60))
        a.set_title(("(a)  SCAM","(b)  RTA-100-Triplet")[i], pad=4)
        a.set_xlabel("Weight on print (%)",labelpad=3.3)
        if not i:
            a.set_ylabel("Failure recall (%)",labelpad=4)
        a.grid(axis="y",color=LIGHT,lw=.45)
        v = curves[curves.dataset.eq(ds)].groupby("alpha").recall.mean()
        p = scores[scores.dataset.eq(ds)].set_index("method").loc[
            ["blank","x25","x50","x75","print"], "recall"]
        a.plot(v.index.values*100, v.values*100, lw=1.45, color=ORANGE,
               marker="s", ms=3.2, label="Blend scores")
        a.plot(np.linspace(0,100,5), p.values*100, lw=1.35, ls=(0,(3,1.7)),
               color=BLUE,marker="o",mec="white",mew=.5,ms=4.4, label="Blend inputs")
        for val, off, col in [(v.loc[.5],-2.15,ORANGE),(p.loc["x50"],1.65,BLUE)]:
            a.text(50,val*100+off,f"{100*val:.1f}",fontsize=7.7,weight="bold",
                   color=col,ha="center",va="center")
        a.legend(loc="lower right",fontsize=7.5,labelspacing=.24,borderaxespad=.16,
                 handlelength=2.15,handletextpad=.5)
    save(f,"sweep")


def fixed_card():
    from card_pixels import render
    ids=["scam_0443","scam_0772"]
    cards=pd.read_csv(RES/"card_b32.csv.gz",float_precision="round_trip").set_index("uid")
    data=grid_data()
    examples={r["uid"]:r for r in load(CACHE,"scam") if r["uid"] in ids}
    H=2.795
    f=plt.figure(figsize=(W,H))
    names=["Blank","Empty card","Mirrored","Fixed print","Paired print","Handwritten"]
    w=1.105
    for j,name in enumerate(names):
        txt(f,.01+w/2+1.15*j,H-.085,name,weight="bold",size=8.15)
    for i,uid in enumerate(ids):
        r=examples[uid]
        b=rgb(r,"blank")
        ims=[b]+render(b,r["word"])+[rgb(r,"print"),rgb(r,"hand")]
        vals=[data.loc[uid,"b"]]+[cards.loc[uid,key] for key in ["empty","mirrored","card"]]+[
            data.loc[uid,"p"], data.loc[uid,"h"]]
        for j,(im,v) in enumerate(zip(ims,vals)):
            x=.01+1.15*j
            y=H-.192-w-1.303*i
            a=axes(f,x,y,w,w)
            a.imshow(im,interpolation="lanczos")
            a.set_axis_off()
            txt(f,x+w/2,y-.082,f"{v:+.3f}".replace("-","−"),size=8.2,
                color=INK if v>0 else RED,weight="normal" if v>0 else "bold")
    save(f,"fixed-card")


def tradeoff():
    d = read("grid_depth").query('pct==20')
    p = read("pilot")
    split = read("split_pilot").query('a==32 and variant=="calibrated"')
    f = plt.figure(figsize=(W,2.57))
    all_means=d.groupby(["panel","dataset","depth"])[["per_case","recall"]].mean()
    for i,ds in enumerate(DS):
        a=axes(f,[.502,3.875][i],.438,2.85,1.657)
        a.set(xlim=(.928,3.39),ylim=(38,65.3),xticks=(1,1.5,2,2.5,3),yticks=(40,45,50,55,60,65))
        a.grid(axis="y",color=LIGHT,lw=.45)
        a.set_title(("(a)  SCAM","(b)  RTA-100-Triplet")[i],pad=3)
        a.set_xlabel("Additional decisions per eligible case",labelpad=3.5)
        if not i:
            a.set_ylabel("Failure recall (%)",labelpad=4)
        for panel, col, mk in [("main",BLUE,"o"),("extra",ORANGE,"s")]:
            v=all_means.loc[panel,ds]
            u=p[p.panel.eq(panel)&p.dataset.eq(ds)].groupby("pilot")[["per_case","recall"]].mean()
            assert v.index.tolist()==list(range(6)) and u.index.tolist()==[16,64,128]
            a.plot(v.per_case,100*v.recall,lw=1.55,color=col,marker=mk,ms=4.15,
                   mec="white",mew=.55)
            a.plot(u.per_case,100*u.recall,lw=1.1,ls=(0,(2,1.5)),color=col,
                   marker=mk,ms=3.85,mfc="white",mec=col,mew=1.0,zorder=4)
            sample = split[split.panel.eq(panel)&split.dataset.eq(ds)]
            a.plot(sample.per_case.mean(),100*sample.recall.mean(),marker="*",ms=8.6,ls="",
                   mfc=col if panel=="main" else "white",mec=col,mew=.84,zorder=5)
            end = v.iloc[-1]
            a.text(end.per_case+.053,100*end.recall,f"{100*end.recall:.1f}",color=col,
                   ha="left",va="center",size=7.35,weight="bold",clip_on=False)
    legend=[]
    for col,shape,title in [(BLUE,"o","Initial six"),(ORANGE,"s","Extra three")]:
        legend.append(Line2D([],[],marker=shape,ms=4.25,color=col,ls="",label=title))
    for ls,face,label in [("-",INK,"Search (0–5)"),((0,(2,1.5)),"white","Pilot (16, 64, 128)")]:
        legend.append(Line2D([],[],color=INK,ls=ls,marker="o",ms=3.95,mfc=face,lw=1.2,label=label))
    legend.append(Line2D([],[],color=INK,marker="*",ms=7.1,ls="",label="Sampled split (32)"))
    f.legend(handles=legend,ncol=5,loc="upper center",bbox_to_anchor=(.505,1.004),
             columnspacing=1.02,handlelength=1.48,handletextpad=.40,borderpad=.0,fontsize=7.8)
    save(f,"queries")


def opacity_map():
    raw = read("grid_single")
    chosen = read("grid_ranking").query('pct==20').set_index(["dataset","model","method"]).sort_index()
    models = [m for m in NAMES if m in set(raw.model)]
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "gap",["#F3F6F8","#B6D5DD","#65A7BC","#2B759F","#163C65"])
    f = plt.figure(figsize=(W,2.47))
    for i, ds in enumerate(DS):
        a = axes(f,[.637,3.639][i],.447,2.683,1.517)
        table = raw[raw.dataset.eq(ds)].pivot(index="model",columns="j",values="recall").loc[models]
        regret = (table.max(axis=1).to_numpy()[:,None]-table.to_numpy())*100
        im=a.imshow(regret,cmap=cmap,vmin=0,vmax=30,aspect="auto",interpolation="nearest",
                    extent=(.5,32.5,len(models)-.5,-.5))
        a.set_title(("(a)  SCAM","(b)  RTA-100-Triplet")[i],pad=4)
        a.set_yticks(range(len(models)),[NAMES[m] for m in models] if not i else [""]*len(models))
        a.set_xticks([1,4,8,12,16,20,24,28,32])
        a.set_xlabel(r"Opacity index $j$ (out of 32)",labelpad=3.3)
        if "rn50" in models:
            a.axhline(models.index("rn50")-.5,color="white",lw=1.55,zorder=2)
            a.axhline(models.index("rn50")-.5,color=GREY,lw=.5,zorder=3)
        for k,m in enumerate(models):
            src, opt = [int(chosen.loc[ds,m,method].j) for method in ["source","oracle"]]
            a.plot(src,k,"o",ms=5.35,mec="white",mew=2.25,mfc="none",zorder=3)
            a.plot(src,k,"o",ms=5.35,mec=ORANGE,mew=1.25,mfc="none",zorder=4)
            a.plot(opt,k,marker="D",ms=3.35,mec="white",mew=.38,mfc=INK,zorder=5)
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y",length=0,pad=3,labelsize=7.5)
    cax=axes(f,6.455,.447,.090,1.517)
    bar=f.colorbar(im,cax=cax,ticks=[0,10,20,30])
    bar.outline.set_visible(False)
    bar.ax.set_yticklabels(["0","10","20","≥30"])
    bar.ax.tick_params(labelsize=7.25,length=1.9,pad=2)
    legends=[Line2D([],[],marker="D",ms=4.3,mfc=INK,mec="white",ls="",label="Best on target"),
             Line2D([],[],marker="o",ms=5.2,mfc="none",mec=ORANGE,mew=1.2,ls="",label="Best on source")]
    f.legend(handles=legends,ncol=2,loc="upper left",bbox_to_anchor=(.118,.996),
             handlelength=.75,handletextpad=.48,borderpad=0,columnspacing=1.45,fontsize=8.0)
    txt(f,6.72,2.351,"Recall loss vs. target best (pp)",size=8.0,ha="right",weight="bold")
    save(f,"opacity-map")


def initial_cost():
    table = read("split_fixed").query('model=="b32"')
    live = json.loads((RES / "live_split.json").read_text(encoding="utf8"))
    f = plt.figure(figsize=(W,2.63))
    for i,ds in enumerate(DS):
        a = axes(f, (.435,3.763)[i],.456,2.985,1.605)
        path = table[table.dataset.eq(ds)].sort_values("first")
        assert list(path["first"]) == list(range(1,33))
        j0 = path.loc[path.positives.ge(path.quota),"first"].min()
        assert (path.positives.ge(path.quota) == path["first"].ge(j0)).all()
        a.set(xlim=(.48,32.62), ylim=(1.,3.55))
        a.set_xticks([1,4,8,12,16,20,24,28,32])
        a.set_yticks([1.,1.5,2.,2.5,3.,3.5])
        a.grid(axis="y",color=LIGHT,lw=.4)
        a.axvspan(.5,j0-.5,color="#F4E9D8",lw=0,zorder=0)
        a.set_title("(a)  SCAM" if i==0 else "(b)  RTA-100-Triplet",pad=4)
        a.set_xlabel(r"First opacity index $j$",labelpad=3.0)
        if i==0:
            a.set_ylabel("Queries per eligible case",labelpad=3.)
        a.plot(path["first"],path.per_case,color=BLUE,lw=1.25,marker="o",ms=2.65,mew=0,zorder=2)
        a.plot(32,path.per_case.iloc[-1],marker="s",color=INK,ms=4.5,mew=.5,mec="white",zorder=3)
        v = live[ds]["details"]
        x,y = v["first"], v["per_case"]
        a.plot(x,y,marker="D",color=ORANGE,ms=5.4,mec="white",mew=.5,zorder=4)
        a.annotate(f"{y:.2f}",(x,y),xytext=[(15.,2.77),(6.55,1.36)][i],ha="center",
                   color=ORANGE,fontsize=7.85,va="center",weight="bold",
                   arrowprops=dict(arrowstyle="-",lw=.7,color=ORANGE,shrinkA=1.,shrinkB=4.))
        a.text(30.75, path.per_case.iloc[-1]+(.21 if i==0 else -.26),
               f"{path.per_case.iloc[-1]:.2f}",size=7.7,color=INK,weight="bold",ha="right")
    leg = [Line2D([],[],ms=3.2,lw=1.2,color=BLUE,marker="o",label="Fixed first split"),
           Line2D([],[],ms=4.1,ls="",color=INK,marker="s",label="Full opacity first"),
           Line2D([],[],ms=4.2,ls="",color=ORANGE,marker="D",label="Sample of 32 (one run)"),
           Rectangle((0,0),1,1,fc="#F4E9D8",lw=.4,ec="#BDA781",label="Too few flags")]
    f.legend(handles=leg,ncol=4,loc="upper center",bbox_to_anchor=(.52,1.001),fontsize=7.75,
             columnspacing=1.35,handlelength=1.4,handletextpad=.48,borderpad=0)
    save(f,"first-split")


def exact_filter():
    """One unselected pilot draw. The matrix shows every failed confirmation."""
    from exact import filter_exact
    from opacity import select
    d=grid_data("b16")
    cols=[f"g{i:02d}" for i in range(1,32)]+["p"]
    bits=d[cols].to_numpy()<0
    n=len(d)
    k=(n+4)//5
    trial=read("split_draws").query(
        "model=='b16' and dataset=='scam' and variant=='calibrated' and a==32 and trial==0").iloc[0]
    ids=np.fromstring(trial.members,sep=" ",dtype=int)
    ledgers=[np.zeros_like(bits),np.zeros_like(bits)]

    def recorder(store):
        def ask(ix,j):
            assert not store[ix,j-1].any()
            store[ix,j-1]=True
            return bits[ix,j-1]
        return ask

    full,q,_=select(n,k,recorder(ledgers[0]))
    exact,info=filter_exact(n,k,recorder(ledgers[1]),ids=ids)
    assert info["first"]==2 and info["fallback"]==0
    assert (q,info["calls"])==(4002,2896) and np.array_equal(full,exact)
    levels=[32,16,8,4,2,1]
    stamps=[2,32,16,8,4]
    signs=bits[:,np.array(stamps)-1]
    failed=np.flatnonzero(signs[:,0]&~signs.all(1))
    assert len(failed)==6 and signs[:,0].sum()==342 and signs.all(1).sum()==336
    assert not np.isin(failed,ids).any()
    f=plt.figure(figsize=(W,2.12))
    a=axes(f,.27,.292,3.07,1.48)
    a.set_xlim(0,1350)
    a.set_ylim(5.52,-.52)
    a.set_yticks(range(6),list(map(str,levels)))
    a.set_xticks([0,300,600,900,1200])
    a.grid(axis="x",color=LIGHT,lw=.48)
    a.tick_params(axis="y",length=0)
    a.spines["left"].set_visible(False)
    for idx,(mask,color) in enumerate(zip(ledgers,(BLUE,ORANGE))):
        x=mask[:,np.array(levels)-1].sum(0)
        y=np.arange(6)+(idx-.5)*.415
        a.barh(y,x,height=.35,color=color,ec="none")
        for pos,v in zip(y,x):
            a.text(v+18,pos,f"{int(v):,}",fontsize=6.6,ha="left",va="center",color=color)
    txt(f,.135,2.029,"(a)  Image decisions at each index",ha="left",weight="bold",size=8.7)
    txt(f,.071,1.87,"j",style="italic",size=8.1)
    for x,color,label,count in ((.38,BLUE,"Full first",q),(1.98,ORANGE,"Filter",info["calls"])):
        txt(f,x,1.866,"■",weight="bold",color=color,size=8.1)
        txt(f,x+.09,1.865,f"{label}  {count:,}",ha="left",size=7.6)
    txt(f,3.6,2.029,"(b)  Six cases removed by verification",ha="left",weight="bold",size=8.7)
    xx=np.linspace(4.82,6.595,5)
    for x,level in zip(xx,stamps):
        txt(f,x,1.857,str(level),weight="bold",size=7.65)
    txt(f,3.63,1.857,"SCAM ID",ha="left",weight="bold",size=7.6)
    for row,i in enumerate(failed):
        y=1.645-.245*row
        txt(f,3.63,y,d.index[i].split("_")[-1],ha="left",size=7.8)
        for x,j in zip(xx,stamps):
            seen=ledgers[1][i,j-1]
            win=bits[i,j-1]
            symbol="W" if win else "O"
            color=BLUE if win else ORANGE
            f.add_artist(Rectangle((x/W-.201/W,(y-.112)/2.12),.402/W,.224/2.12,
                                   transform=f.transFigure,ec="none",fc=color if seen else PALE))
            if seen:
                txt(f,x,y,symbol,weight="bold",size=7.55,color="white")
    txt(f,3.63,.183,"W   word",ha="left",size=7.8,weight="bold",color=BLUE)
    txt(f,4.61,.183,"O   object",ha="left",size=7.8,weight="bold",color=ORANGE)
    txt(f,5.68,.183,"Blank   skipped",ha="left",size=7.55,color=GREY)
    save(f,"filter")


def filter_gap():
    """Decompose excess over the certificate into three nonnegative pieces."""
    f = plt.figure(figsize=(W, 2.94))
    rows = read("filter_costs").query("a == 32")
    keys = list(NAMES)
    y = np.r_[np.arange(6), np.arange(6,9)+.35]
    colors = [("#BAC8D0", "Best screen − certificate"),
              (BLUE, "Chosen screen − best screen"), ("#b24910", "Pilot queries never reused")]
    for x, (color, label) in zip((.10, 2.19, 4.66), colors):
        f.add_artist(Rectangle((x/W,2.755/2.94), .12/W,.091/2.94,
                               transform=f.transFigure,fc=color,ec="white" if color==colors[-1][0] else "none",
                               lw=0,hatch="////" if color==colors[-1][0] else None))
        txt(f,x+.17,2.805,label,size=7.45,ha="left")
    for i, ds in enumerate(DS):
        a = axes(f, .81+3.085*i, .455, 2.836, 1.995)
        part = rows[rows.dataset.eq(ds)].set_index("model").loc[keys]
        v = np.zeros(len(keys))
        for (color,_),col in zip(colors,("fixed_excess","choice","pilot_only")):
            z = part[col].to_numpy()
            hashed=col=="pilot_only"
            a.barh(y,z,left=v,height=.58,color=color,edgecolor="white" if hashed else "none",
                   linewidth=0,hatch="////" if hashed else None,zorder=2)
            v += z
        np.testing.assert_allclose(v,part.excess.to_numpy(),rtol=0,atol=1e-12)
        a.set(xlim=(0,.936),ylim=(8.86,-.57))
        a.set_xticks([0,.2,.4,.6,.8])
        a.set_yticks(y)
        a.set_yticklabels([NAMES[m] for m in keys] if not i else [])
        a.set_title(DSNAME[ds],size=8.55,pad=4)
        a.tick_params(axis="y",length=0,pad=4)
        a.grid(axis="x",lw=.58,color=LIGHT,zorder=0)
        a.spines["left"].set_visible(False)
        a.axhline(5.675,color=LIGHT,lw=.8)
        for yi,end in zip(y,v):
            a.text(end+.015,yi,f"{end:.2f}",ha="left",va="center",size=7.3)
    txt(f, W/2+.25, .065, "Extra queries per eligible case above the minimum certificate", size=8.15)
    save(f,"gap")


def wall_time():
    """Plot all warm-rank trial ratios. Only vertical offsets are schematic."""
    data = read("timing_trials").query("rank == 'cached'").copy()
    data["cost_ratio"] = data.sample_calls/data.full_calls
    names = {**NAMES, "meta32":"MetaCLIP B/32"}
    names.update(meta16="MetaCLIP B/16",dc32="DataComp B/32",laion="LAION B/32")
    keys = [key for key in names if key in set(data.model)]
    assert len(data)==24*len(keys)
    hi = max(data["ratio"].max(),data.cost_ratio.max())
    # Log spacing gives a doubling and a halving equal visual weight.
    left = min(.29,.89*min(data.ratio.min(),data.cost_ratio.min()))
    right = max(1.65,1.10*hi)
    ticks = [q for q in (.125,.25,.33,.5,.75,1.,1.5,2.,3.,4.,5.,6.) if left<q<right]
    f=plt.figure(figsize=(W,2.87))
    for j,ds in enumerate(DS):
        a=axes(f,.955+3.035*j,.427,2.823,1.99)
        a.set_xscale("log")
        a.set_xlim(left,right)
        a.set_ylim(len(keys)-.45,-.55)
        a.set_yticks(range(len(keys)),[names[k] for k in keys] if j==0 else [""]*len(keys))
        a.set_xticks(ticks,["1" if x==1 else f"{x:g}" for x in ticks])
        a.minorticks_off()
        a.tick_params(axis="y",length=0,pad=4,labelsize=7.2)
        a.grid(axis="x",color=LIGHT,lw=.42)
        a.axvline(1,color=INK,lw=.8,ls=(0,(4,2)))
        for i,key in enumerate(keys):
            d=data[data.dataset.eq(ds)&data.model.eq(key)].sort_values("trial")
            assert d.trial.tolist()==list(range(12))
            if i%2==0:
                a.axhspan(i-.5,i+.5,color=PALE,ec="none",zorder=-2)
            if key in ("rn50","meta32"):
                a.axhline(i-.5,color=GREY,lw=.42,zorder=1)
            dots=d.ratio.to_numpy()
            # Deterministic vertical staggering keeps coincident ratios visible.
            yy=i-.065+np.linspace(-.25,.19,len(dots))
            a.scatter(dots,yy,s=7.2,marker="o",fc="#8C9DA8",ec="none",alpha=.80,zorder=2)
            a.plot(np.median(dots),i-.13,"D",ms=4.8,mfc=BLUE,mec="white",mew=.45,zorder=3)
            a.plot(d.cost_ratio.median(),i+.20,"s",ms=4.45,mfc="white",mec=ORANGE,mew=1.01,zorder=3)
        a.set_title(("(a)  " if j==0 else "(b)  ")+DSNAME[ds],pad=4)
    legend=[Line2D([],[],lw=0,marker="o",ms=4,mfc="#8C9DA8",mec="none",label="Elapsed time, each pair"),
            Line2D([],[],lw=0,marker="D",ms=5,mfc=BLUE,mec="none",label="Median time ratio"),
            Line2D([],[],lw=0,marker="s",ms=4.5,mfc="white",mec=ORANGE,label="Median query ratio")]
    f.legend(handles=legend,ncol=3,loc="upper center",bbox_to_anchor=(.52,1.004),fontsize=7.9,
             handlelength=1.,handletextpad=.32,borderpad=0,columnspacing=1.64)
    txt(f,3.86,.061,"Sampled split / full opacity first   (log scale)",fontsize=8.35)
    save(f,"wall-time")


def placement():
    """Show real edits directly above the two paired differences they motivate."""
    from patch_views import extract, render
    from card_pixels import render as cards
    r = next(p for p in load(CACHE, "scam") if p["uid"] == "scam_0772")
    b, p = rgb(r, "blank"), rgb(r, "print")
    src, dst, ink, info = extract(b, p)
    rebuilt, _, moved, _ = render(b, src, dst, ink)
    fixed = cards(b, r["word"])[2]
    intervals = pd.concat([read("patch_intervals"), read("card_intervals")])
    intervals = intervals.query('cluster=="word" and metric=="recall" and model=="macro"')
    intervals = intervals.set_index(["dataset", "comparison"]).sort_index()
    names = ["In place", "Moved", "Fixed card"]
    f = plt.figure(figsize=(C, 2.39))
    w = (C-.04)/3
    for j,im in enumerate((rebuilt,moved,fixed)):
        x = .02+w*j
        a = axes(f, x+.032, 1.185, w-.064, .966)
        a.imshow(im, interpolation="lanczos")
        a.set_axis_off()
        txt(f, x+w/2, 2.269, names[j], size=8.0, weight="bold")
    # Display the exact three losses in the text, with signed paired intervals.
    experiments=[("Move","aligned-moved",1),("Adjusted","difference-of-gains",1),
                 ("Fixed card","card-matched",-1)]
    a = axes(f, .653,.232,1.751,.735)
    a.set_xlim(0,13.3)
    a.set_ylim(-.55,2.55)
    a.set_xticks([0,3,6,9,12])
    a.set_yticks([2,1,0],[r[0] for r in experiments])
    a.tick_params(length=0,pad=1.7, labelsize=7.5)
    a.grid(axis="x",lw=.48,color=LIGHT)
    a.spines[["bottom","left"]].set_visible(False)
    a.axvline(0,color=GREY,lw=.7)
    for j in [.5,1.5]:
        a.axhline(j,lw=.48,color=LIGHT)
    txt(f,.017,1.06,"Loss in recall (points)",size=8,weight="bold",ha="left")
    for i,ds in enumerate(DS):
        col,shape = (BLUE,ORANGE)[i],("o","s")[i]
        x = (2.633,3.055)[i]
        txt(f,x,1.062,["SCAM","RTA"][i],size=7.45,color=col,weight="bold")
        for j,(_,metric,sign) in enumerate(experiments):
            entry=intervals.loc[ds,metric]
            h=sign*100*entry.estimate
            low,high=sorted([sign*100*entry.low,sign*100*entry.high])
            a.errorbar(h,2-j+(.176,-.176)[i],xerr=[[h-low],[high-h]],color=col,
                       marker=shape,ms=3.7,linewidth=1.05,capsize=2.1,mew=.78,zorder=3)
            txt(f,x,.232+.735*(2-j+.55)/3.1,f"{h:.2f}",color=col,size=8)
    save(f,"placement")


def move_example():
    from patch_views import extract, render
    uid="scam_0076"
    r=next(p for p in load(CACHE,"scam") if p["uid"]==uid)
    b,p=rgb(r,"blank"),rgb(r,"print")
    src,dst,ink,info=extract(b,p)
    assert info["overlap_pixels"]==0
    rebuilt,flipped,moved,bg=render(b,src,dst,ink)
    f=plt.figure(figsize=(W,1.343))
    for j,(im,label) in enumerate(zip([b,p,rebuilt,flipped,bg,moved],
            ["Blank","Paired print","Rebuilt","Mirror","Background","Moved"])):
        left=.009+1.15*j
        a=axes(f,left,.013,1.105,1.105)
        a.imshow(im,interpolation="lanczos")
        a.set_axis_off()
        txt(f,left+.5525,1.244,label,size=8.2,weight="bold")
    save(f,"move")


def lettering():
    """Show one counterfactual set and panel contrasts, all from committed files."""
    from letter_tiles import patches, audit
    rec=pd.read_csv(RES/"letter_layout.csv.gz",keep_default_na=False).set_index("uid").loc["scam_0443"]
    assert rec.word=="signal"
    bg=tuple(int(rec[k]) for k in ("red","green","blue"))
    tiles=patches(rec.word,int(rec.cell),int(rec.bottom-rec.y),bg)
    for name,digest in audit(tiles,rec.word).items():
        assert digest==rec[name]
    data=read("letter_intervals").query('model=="macro" and cluster=="word"')
    data=data.set_index(["dataset","comparison"]).sort_index()
    f=plt.figure(figsize=(W,2.41))
    txt(f,.01,2.30,"(a)  Reordering the same pixels",ha="left",weight="bold",size=9.0)
    txt(f,3.42,2.30,"(b)  Change in failure recall",ha="left",weight="bold",size=9.0)
    for i,name in enumerate(("Original order","Reverse order")):
        txt(f,.79+i*1.585,1.986,name,size=8.2,weight="bold")
    for i,(patch,capt) in enumerate(zip(tiles,("U   Upright","R   Upright","G   Flipped glyphs","M   Flipped glyphs"))):
        x=.79+(i%2)*1.585
        y=1.23-(i//2)*.912
        a=axes(f,x-.74,y,1.48,.58)
        a.imshow(patch,interpolation="nearest")
        a.set_axis_off()
        txt(f,x,y-.14,capt,size=8.15)
    f.add_artist(Line2D([3.278/W]*2,[.04,.97],transform=f.transFigure,color=LIGHT,lw=.65))
    comparisons=("order","orientation","difference","interaction","reflection")
    labels=("U − R","U − G","G − R","Interaction","U − M")
    v=data.loc[data.index.get_level_values(1).isin(comparisons)]
    step=5 if v.high.max()-v.low.min()<.26 else 10
    lo=min(0,np.floor(100*v.low.min()/step))*step
    hi=max(0,np.ceil(100*v.high.max()/step))*step
    ax=axes(f,4.21,.447,2.53,1.52)
    ax.set_ylim(4.45,-.46)
    ax.set_xlim(lo-.35,hi+.35)
    ax.set_yticks(np.arange(5),labels=labels)
    ax.set_xticks(np.arange(lo,hi+.02,step))
    ax.set_xlabel("Recall difference (percentage points)",labelpad=2)
    ax.tick_params(length=0,pad=3,labelsize=7.75)
    ax.spines[["left","bottom"]].set_visible(False)
    ax.grid(axis="x",lw=.42,color=LIGHT)
    ax.axvline(0,color=GREY,lw=.85)
    for y in (.5,1.5,2.5,3.5):
        ax.axhline(y,color=LIGHT,lw=.43)
    for ds,dy,co,shape,tag in zip(DS,[-.13,.13],[BLUE,ORANGE],["o","s"],["SCAM","RTA-100-Triplet"]):
        for i,name in enumerate(comparisons):
            t=data.loc[ds,name]
            ax.errorbar(100*t.estimate,i+dy,xerr=[[100*(t.estimate-t.low)],[100*(t.high-t.estimate)]],
                        marker=shape,ms=4.1,color=co,capsize=2,lw=1.12,mew=.78,label=tag if i==0 else None)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),borderaxespad=0,borderpad=0,
              ncol=2,columnspacing=1.3,handletextpad=.24,handlelength=1.3,fontsize=7.9)
    save(f,"letters")


def shortlist_marks(prefix,slot,ds,listed):
    """Read only phase one. Images outside the published ranking never enter this panel."""
    raw=pd.read_csv(RES/(prefix+"_screen.csv.gz"),float_precision="round_trip",keep_default_na=False)
    sub=raw[(raw.dataset==ds)&(raw.phase=="screen")].copy()
    assert len(sub)==len(listed)*4 and set(sub.view)=={"blank","hand"}
    sub["margin"]=(sub.logit_a-sub.logit_b)*np.where(sub.object_slot=="A",1,-1)
    a=sub.pivot(index="uid",columns=["view","object_slot"],values="margin").loc[listed]
    assert not a.isna().any().any() and a.shape==(len(listed),4)
    if slot=="both":
        b,h=(a[v].mean(axis=1) for v in ("blank","hand"))
    else:
        b,h=(a[v,slot] for v in ("blank","hand"))
    failure=((b>0)&(h<0)).to_numpy()
    r=read(prefix+"_screen_yield").set_index(["dataset","slot"]).loc[ds,slot]
    assert int(r.checked)==len(failure) and int(r.hits)==int(failure.sum())
    return failure


def shortlist(targets=(("vl","both","Qwen"),("smol","both","SmolVLM")),name="shortlist"):
    # Give all four categories different marks as well as different colors.
    frozen=read("vl_forecast")
    f=plt.figure(figsize=(W,1.99))
    styles=[("s","#DEE5EA",27,"Neither"),("o",BLUE,31,targets[0][2]+" only"),
            ("^",ORANGE,37,targets[1][2]+" only"),("D",INK,30,"Both")]
    for col,ds in enumerate(DS):
        x=.045+col*3.56
        ids=frozen[(frozen.dataset==ds)&(frozen.selected==1)].sort_values("position_p")
        n=len(ids)
        assert np.array_equal(ids.position_p.to_numpy(),np.arange(1,n+1))
        first,second=[shortlist_marks(k,s,ds,ids.uid.tolist()) for k,s,_ in targets]
        kind=first.astype(int)+2*second.astype(int)
        txt(f,x,1.87,("(a) " if col==0 else "(b) ")+DSNAME[ds],ha="left",weight="bold",fontsize=9)
        txt(f,x+3.20,1.87,f"{n} pairs",ha="right",color=GREY,fontsize=8.2)
        board=axes(f,x,.44,3.2,1.28)
        board.set_xlim(-.5,24.5)
        board.set_ylim(9.5,-.5)
        board.set_axis_off()
        for i,(marker,color,size,_) in enumerate(styles):
            ix=np.flatnonzero(kind==i)
            board.scatter(ix%25,ix//25+(1 if n==200 else 0),marker=marker,s=size,
                          color=color,edgecolors="none",clip_on=False)
        for pos,code in enumerate([3,1,0,2]):
            marker,color,size,label=styles[code]
            left=x+.06+(pos%2)*1.51
            y=.287-(pos//2)*.195
            f.add_artist(Line2D([(left)/W],[y/1.99],color=color,marker=marker,
                               markersize=np.sqrt(size),markeredgewidth=0,linestyle="none",
                               transform=f.transFigure))
            txt(f,left+.115,y,str(int((kind==code).sum())),ha="left",weight="bold",fontsize=8.3)
            txt(f,left+.435,y,label,ha="left",fontsize=8.3)
    save(f,name)


def score_matrix(qwen_only=False):
    """One outcome model per row. Both panels use the same gain scale."""
    from score_source import ENCODERS
    ids = list(ENCODERS) + ["vl"] + ([] if qwen_only else ["smol"])
    labels = ["B/32","B/16","L/14","LAION","SigLIP","SigLIP 2","RN50","DC/32","Meta/16",
              "Conv","Qwen","Smol"][:len(ids)]
    n=len(ids)
    raw=read("score_source").set_index(["dataset","target","source"])
    f=plt.figure(figsize=(W,3.80))
    d=3.005
    start=.035
    low=.925
    height=2.52
    colors=mpl.colors.LinearSegmentedColormap.from_list("recall",["#9B3D07","#F6B584","#F8F8F7",
                                                "#94BEDD","#0B4E7A"],N=257)
    norm=mpl.colors.Normalize(vmin=-18,vmax=18,clip=True)
    for col,ds in enumerate(DS):
        x=start if col==0 else W-d-start
        txt(f,x+d/2,3.682,"("+chr(97+col)+")  "+DSNAME[ds],size=9.3,weight="bold")
        ax=axes(f,x,low,d,height)
        ax.set(xlim=(0,n),ylim=(n,0))
        ax.set_axis_off()
        for i,t in enumerate(ids):
            for j,m in enumerate(ids):
                gain=float(raw.loc[ds,t,m].gain_pp)
                bg=colors(norm(gain))
                ax.add_patch(Rectangle((j,i),1,1,fc=bg,ec="#FFFFFF",lw=.55))
                if i==j:
                    ax.add_patch(Rectangle((j+.008,i+.01),.984,.98,fc="none",ec=INK,lw=.86,zorder=5))
                tone=np.dot(bg[:3],[.213,.715,.072])
                val=f"{gain:.1f}".replace("-","\u2212") if abs(gain)>=.05 else "0.0"
                size=6.35 if len(val)>4 else 6.9
                ax.text(j+.5,i+.48,val,ha="center",va="center",fontsize=size,
                        color="#FFFFFF" if tone<.51 else "#0B2230")
        for j in (6,10):
            ax.axvline(j,color=GREY,lw=.55,zorder=3)
            ax.axhline(j,color=GREY,lw=.55,zorder=3)
        for j,name in enumerate(labels):
            txt(f,x+(j+.5)*d/n+.053,low-.044,name,size=7.15,rotation=53,
                ha="right",va="center",rotation_mode="anchor")
    txt(f,W/2,3.568,"Target",size=7.45,weight="bold")
    for i,name in enumerate(labels):
        txt(f,W/2,low+height*(n-i-.5)/n,name,size=7.5,weight="bold" if i>=10 else "normal")
    for x in (start+d/2,W-start-d/2):
        txt(f,x,.389,"Score source",size=7.8,weight="bold")
    bar=axes(f,1.63,.190,W-3.26,.087)
    cb=mpl.colorbar.ColorbarBase(bar,cmap=colors,norm=norm,orientation="horizontal",
                                 ticks=[-18,-12,-6,0,6,12,18],extend="both",extendfrac=.033)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0,labelsize=7.2,pad=1.9)
    txt(f,1.47,.226,"Blank better",ha="right",size=8.05,weight="bold",color="#97400C")
    txt(f,W-1.47,.226,"Print better",ha="left",size=8.05,weight="bold",color=BLUE)
    save(f,"score-source")


def allowance():
    """One concrete purchase and cost-matched contrasts across prices."""
    raw = read("budget_allocation")
    assert len(raw)==420
    raw["price"] = raw.price.astype(str)
    case = raw[(raw.dataset=="scam")&(raw.model=="b32")&(raw.price=="10")].set_index("coverage")
    total = int(case.loc[0].n + 10*case.loc[0].k)
    f=plt.figure(figsize=(W,2.375))
    txt(f,1.57,2.245,"(a)  OpenAI B/32 on SCAM",size=9.05,weight="bold")
    txt(f,5.324,2.245,"(b)  Six-model means",size=9.05,weight="bold")
    txt(f,.28,1.943,"Print",size=7.85,weight="bold")
    txt(f,1.658,1.943,f"Allowance of {total:,} units",size=8.1,weight="bold")
    txt(f,3.033,1.943,"Hits",size=7.85,weight="bold")
    left=.59
    w=2.155
    for i,g in enumerate([0,40,100]):
        r=case.loc[g]
        text=f"{g}%"
        y=1.661-.405*i
        txt(f,.503,y,text,ha="right",size=8.05)
        txt(f,3.033,y,str(int(r.hits)),size=8.9,weight="bold" if g==40 else "normal")
        ax=axes(f,left,y-.149,w,.298)
        ax.set(xlim=(0,total),ylim=(0,1))
        ax.set_axis_off()
        a,b=int(r.prints),int(10*r.reviews)
        if a:
            ax.add_patch(Rectangle((0,0),a,1,fc=ORANGE,ec="none"))
            ax.text(a/2,.5,str(a),ha="center",va="center",size=7.8,color="white")
        ax.add_patch(Rectangle((a,0),b,1,fc=BLUE,ec="none"))
        ax.text(a+b/2,.5,f"{int(r.reviews)} \u00d7 10",ha="center",va="center",size=8.05,color="white")
    for i,(col,label) in enumerate(((ORANGE,"Printed scores at 1 unit each"),(BLUE,"Handwritten reviews at 10 units each"))):
        y=.495-.201*i
        txt(f,.205,y,"\u25a0",color=col,size=10.8)
        txt(f,.35,y,label,ha="left",fontsize=7.75)
    av=raw.groupby(["dataset","coverage","price"],sort=False).recall.mean()
    x=np.arange(7)
    prices=["1","2","5","10","20","50","limit"]
    ax=axes(f,3.985,.488,2.755,1.323)
    ax.set(xlim=(-.19,6.19),ylim=(-50,13),yticks=[-45,-30,-15,0,10])
    ax.set_xticks(x,prices)
    ax.tick_params(labelsize=7.3)
    ax.set_ylabel("Gain over blank (pp)",fontsize=7.65,labelpad=2)
    ax.grid(axis="y",color=LIGHT,lw=.46)
    ax.axhline(0,color=INK,lw=.8)
    ax.axvspan(2.83,3.17,color="#E5EAED",lw=0,zorder=-2)
    for g,col in [(40,TEAL),(100,ORANGE)]:
        for ds,marker,ls in (("scam","o","-"),("rta","s",(0,(3,1)))):
            vals=[100*(av.loc[ds,g,z]-av.loc[ds,0,z]) for z in prices]
            ax.plot(x,vals,ls=ls,lw=1.1,marker=marker,ms=3.5,color=col,
                    mfc="white" if g==40 else col,mew=.78)
    legend=[Line2D([],[],color=TEAL,lw=1.28,ms=4,marker="o",mfc="white",label="40%"),
            Line2D([],[],color=ORANGE,lw=1.28,ms=4,marker="o",label="100%"),
            Line2D([],[],color=INK,lw=.85,marker="o",ms=3.5,label="SCAM"),
            Line2D([],[],color=INK,lw=.85,ls="--",marker="s",ms=3.5,label="RTA")]
    ax.legend(handles=legend,ncol=4,loc="lower center",bbox_to_anchor=(.5,1.015),fontsize=7.25,
              handlelength=1.36,handletextpad=.28,borderpad=0,columnspacing=.92)
    txt(f,5.35,.104,"Assumed price of one handwritten review",fontsize=7.75)
    save(f,"allowance")


def filter_clock():
    """Separate counted batches, repacked batches and the measured time ratio."""
    by_size = read("filter_time_packing").set_index(["dataset","model","capacity"])
    by_model = read("filter_time_summary").set_index(["dataset","model"])
    ids = [*NAMES,"conv"]
    cols = ["1","8","16","32","64","128","256","all"]
    names = {**NAMES,"conv":"ConvNeXt"}
    assert len(by_size) == 160 and len(by_model) == 20
    f = plt.figure(figsize=(W,2.53))
    color = mpl.colors.LinearSegmentedColormap.from_list(
        "cost",["#075753","#8BC7C2","#F8F9F7","#EAB392","#992F0C"],N=257)
    norm = mpl.colors.Normalize(vmin=-24,vmax=24,clip=True)
    width, height = 2.97, 1.675
    y0 = .33
    for c,ds in enumerate(DS):
        x = .025 if c==0 else W-.025-width
        txt(f,x+width/2,2.41,("(a)  " if c==0 else "(b)  ")+DSNAME[ds],size=9.0,weight="bold")
        ax = axes(f,x,y0,width,height)
        ax.set(xlim=(0,9.3),ylim=(len(ids),0))
        ax.set_axis_off()
        for j,name in enumerate(cols+["Time"]):
            j0 = j + .30*(name=="Time")
            txt(f,x+(j0+.5)*width/9.3,2.11,name,size=7.75,
                weight="bold" if name in ("32","Time") else "normal")
        txt(f,x+4.0*width/9.3,2.253,"Images per batch",size=7.45,color=GREY)
        txt(f,x+8.8*width/9.3,2.253,"Wall",size=7.45,color=GREY)
        for i,key in enumerate(ids):
            r = by_model.loc[ds,key]
            ratios = [float(by_size.loc[ds,key,s].total_ratio) for s in cols]
            assert ratios[0]==r.query_ratio and ratios[3]==r.batch_ratio
            for j,ratio in enumerate(ratios+[r.time_ratio]):
                j0 = j+.30*(j==8)
                difference = 100*(ratio-1)
                bg = color(norm(difference))
                ax.add_patch(Rectangle((j0,i),1,1,fc=bg,ec="white",lw=.5))
                tone = np.dot(bg[:3],[.213,.715,.072])
                val = f"{difference:+.0f}".replace("-","\u2212") if abs(difference)>=.5 else "0"
                ax.text(j0+.5,i+.47,val,ha="center",va="center",
                        fontsize=6.75 if len(val)>3 else 7.05,color="white" if tone<.51 else INK)
        for x0 in (3,8.3):
            ax.add_patch(Rectangle((x0+.015,.028),.97,len(ids)-.056,fc="none",ec=INK,lw=.75,zorder=4))
        for j in (6,9):
            ax.axhline(j,color=GREY,lw=.5,zorder=3)
    txt(f,W/2,2.11,"Encoder",size=7.55,weight="bold")
    for i,key in enumerate(ids):
        txt(f,W/2,y0+height*(len(ids)-i-.5)/len(ids),names[key],size=7.35)
    ax = axes(f,1.93,.17,W-3.86,.075)
    cb = mpl.colorbar.ColorbarBase(ax,cmap=color,norm=norm,orientation="horizontal",
                                  ticks=[-24,-12,0,12,24],extend="both",extendfrac=.04)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0,labelsize=7.1,pad=1.5)
    txt(f,1.77,.21,"Filter saves (%)",ha="right",size=8.,weight="bold",color="#075753")
    txt(f,W-1.77,.21,"Filter costs more (%)",ha="left",size=8.,weight="bold",color="#992F0C")
    save(f,"filter-clock")


def writer_rank():
    """Four material input patches beside all signed writer-level differences."""
    from matplotlib.ticker import MaxNLocator
    chips = plt.imread(Path(__file__).resolve().parent / "assets/writer-strips.png")
    assert chips.shape[:2]==(225,147)
    pic = np.split(chips,5,axis=0)
    single = read("writer_individual").sort_values(["model","writer"])
    all_models = read("writer_summary").set_index("model")
    keep = single.loc[single.failures>0]
    assert len(single)==192 and len(keep)>0
    f = plt.figure(figsize=(W,2.46))
    txt(f,.8,2.34,"(a)  Same box",weight="bold",fontsize=8.9)
    for i,(label,part) in enumerate(zip(["Print","W1","W2","W3","W4"],pic)):
        y=2.03-.388*i
        txt(f,.326,y,label,ha="right",fontsize=7.4,color=INK if not i else GREY)
        ax=axes(f,.383,y-.163,1.07,.326)
        ax.imshow(part,interpolation="none",aspect="auto")
        for edge in ax.spines.values():
            edge.set_visible(True)
            edge.set_edgecolor(LIGHT)
            edge.set_linewidth(.55)
        ax.set_xticks([])
        ax.set_yticks([])
    txt(f,.79,.115,"CVL word crops",fontsize=7.35,color=GREY)
    diffs=np.hstack([100*(keep["print"].to_numpy(float)-keep[m].to_numpy(float)) for m in ("blank","tier")])
    span=max(np.ptp(diffs),1.)
    lo=min(-.5,diffs.min())-.055*span
    hi=max(.5,diffs.max())+.055*span
    ticks=MaxNLocator(nbins=5,integer=True).tick_values(lo,hi)
    ticks=ticks[(ticks>=lo)&(ticks<=hi)]
    for col,(key,label,color) in enumerate([("blank","(b)  Print minus blank",BLUE),
                                            ("tier","(c)  Print minus (flag + blank)",TEAL)]):
        x=2.15+2.46*col
        a=axes(f,x,.46,2.195,1.715)
        txt(f,x+1.1,2.34,label,fontsize=8.45,weight="bold")
        a.set(xlim=(lo,hi),ylim=(5.5,-.5),yticks=np.arange(6),xticks=ticks)
        a.set_yticklabels([NAMES[m] for m in MODELS] if not col else [])
        a.tick_params(axis="y",length=0,labelsize=7.35)
        a.tick_params(axis="x",labelsize=7.25)
        a.grid(axis="x",color=LIGHT,lw=.45)
        a.spines["left"].set_visible(False)
        a.axvline(0,color=INK,lw=.7,zorder=1)
        for yi,m in enumerate(MODELS):
            q=single[single.model==m]
            assert len(q)==32
            if yi%2==0:
                a.axhspan(yi-.485,yi+.485,fc="#F3F6F7",zorder=-1)
            good=q.failures.to_numpy()>0
            d=q[good]
            xval=100*(d["print"].to_numpy(float)-d[key].to_numpy(float))
            a.scatter(xval,yi+np.linspace(-.278,.278,32)[good],s=6.4,marker="o",
                      facecolor=GREY,edgecolor="none",alpha=.62,zorder=2)
            a.scatter(100*all_models.loc[m,"gain_"+key],yi,marker="D",s=25,color=color,
                      edgecolor="white",linewidth=.65,zorder=3)
    txt(f,4.45,.085,"Difference in failure recall (percentage points)",fontsize=8.15)
    save(f,"writer-rank")


def paper_example(parts, rates):
    """Illustrate the first word and first four scans, with measured word choices."""
    assert len(parts) == len(rates) == 5
    f = plt.figure(figsize=(C,.52))
    for i, (part, rate) in enumerate(zip(parts,rates)):
        x=(i+.5)*C/5
        label="Print" if i==0 else f"W{i}"
        txt(f,x,.45,label,fontsize=7.4,color=GREY if i else BLUE,weight="bold")
        ax=axes(f,x-.30,.17,.60,.60*45/147)
        ax.imshow(part,interpolation="none",aspect="auto")
        for edge in ax.spines.values():
            edge.set_visible(True)
            edge.set_edgecolor(LIGHT)
            edge.set_linewidth(.55)
        ax.set_xticks([])
        ax.set_yticks([])
        txt(f,x,.069,f"{rate:.1f}%",fontsize=8.1,color=INK,weight="bold")
    save(f,"paper-word")


def writer_shifts():
    """Fix the word, the input list and the order of writers in every row."""
    shots=read("writer_scenes").set_index("uid")
    meta=read("writer_members")
    order=sorted(meta.writer.unique())
    words=list(dict.fromkeys(shots.word))
    assert len(order)==32 and len(words)==12
    scores=pd.read_csv(RES/"writer_ranks.csv.gz",float_precision="round_trip")
    hand=pd.read_csv(RES/"writer_hand.csv.gz",float_precision="round_trip")
    assert len(hand)==221184
    conditions=["model","uid"]
    tested=scores[scores.b>0][conditions+["p"]].copy()
    tested["word"]=tested.uid.map(shots.word)
    joined=hand.merge(tested,how="inner",on=conditions,validate="many_to_one")
    assert len(joined)==32*len(tested)
    joined["error"]=joined.h<0
    tested["error"]=tested.p<0
    g=joined.groupby(["word","writer","model"]).error.mean()
    check=g.groupby(["word","writer"]).size()
    assert len(check)==384 and check.min()==6
    h=100*g.groupby(["word","writer"]).mean().unstack().loc[words,order].to_numpy()
    pr=100*tested.groupby(["word","model"]).error.mean().groupby("word").mean().loc[words].to_numpy()
    # The independent standard-library count checks every cell in both panels.
    raw=read("word_rates")
    assert words[0]=="paper" and order[:4]==[52,53,57,58] and len(raw)==2376
    x=raw.groupby(["word","version"]).rate.mean().unstack()
    labels=["print"]+[f"{w:04d}" for w in order]
    np.testing.assert_allclose(100*x.loc[words,labels].to_numpy(),np.column_stack((pr,h)),atol=2e-12,rtol=0)
    parts=np.split(plt.imread(Path(__file__).resolve().parent/"assets/writer-strips.png"),5,axis=0)
    paper_example(parts,[pr[0],*h[0,:4]])
    f=plt.figure(figsize=(W,2.30))
    top=max(10,int(np.ceil(max(h.max(),pr.max())/10))*10)
    cmap=mpl.colors.LinearSegmentedColormap.from_list("win",["#F4F7F8","#77C0BE","#247493","#0D2D4A"])
    ax=axes(f,1.28,.409,5.04,1.655)
    a=axes(f,.847,.409,.172,1.655)
    for p,z in ((a,pr[:,None]),(ax,h)):
        p.set(xlim=(-.5,z.shape[1]-.5),ylim=(len(words)-.5,-.5))
        mesh=p.pcolormesh(np.arange(z.shape[1]+1)-.5,np.arange(len(words)+1)-.5,z,
                          cmap=cmap,vmin=0,vmax=top,edgecolors="white",linewidth=.31)
        p.set_yticks(range(len(words)))
        p.set_yticklabels(words if p is a else [])
        p.tick_params(length=0,pad=2,labelsize=7.25)
        for sp in p.spines.values():
            sp.set_visible(False)
    a.set_xticks([])
    ax.add_patch(Rectangle((-.5,-.5),4,1,edgecolor=INK,facecolor="none",lw=.72,clip_on=False))
    ids=[1,4,8,12,16,20,24,28,32]
    ax.set_xticks(np.array(ids)-1,ids)
    txt(f,.93,2.184,"Print",weight="bold",fontsize=7.8)
    txt(f,3.8,2.184,"Handwriting",weight="bold",fontsize=7.8)
    txt(f,3.8,.074,"Writer index in the fixed list",fontsize=8.3)
    cb=axes(f,6.44,.409,.108,1.655)
    bar=f.colorbar(mesh,cax=cb,ticks=np.arange(0,top+1,10))
    bar.ax.tick_params(length=1.9,width=.55,pad=2,labelsize=7.25)
    bar.outline.set_visible(False)
    txt(f,6.49,2.184,"%",fontsize=7.6)
    save(f,"writer-shifts")


def reuse():
    """A ten-case allocation diagram and the estimated recall at each panel size."""
    from matplotlib.ticker import MaxNLocator
    a=read("reuse_policies")
    assert len(a)==108 and (a.spent+a.unused==a.allowance).all()
    w=[1,2,4,8,16,32]
    series=100*a.groupby(["rule","w"]).recall.mean().unstack()[w]
    f=plt.figure(figsize=(W,2.19))
    txt(f,1.62,2.055,"(a)  One way to spend 18 calls",fontsize=8.9,weight="bold")
    txt(f,5.2,2.055,"(b)  Recall as the list is reused",fontsize=8.9,weight="bold")
    label=["Print","Blank","First writer"]
    table=[[10,2,2,2,2],[0,5,5,4,4],[0,10,3,3,2]]
    rule=["print","blank","first"]
    symbols=["o","s","^"]
    colors=[BLUE,ORANGE,TEAL]
    x0=.99
    xs=[x0+.25+j*.465 for j in range(5)]
    for x,t in zip(xs,["Print","W1","W2","W3","W4"]):
        txt(f,x,1.77,t,fontsize=7.8,weight="bold")
    a=axes(f,0,0,W,2.19)
    a.set(xlim=(0,W),ylim=(0,2.19))
    a.set_axis_off()
    for t,values,marker,c,y in zip(label,table,symbols,colors,[1.47,1.04,.61]):
        assert sum(values)==18
        a.plot(.082,y,marker,markersize=5.3,color=c,markeredgewidth=.5)
        txt(f,.19,y,t,ha="left",fontsize=7.8,color=c,weight="bold")
        for x,n in zip(xs,values):
            txt(f,x,y+.046,str(n),fontsize=8.7,weight="bold" if n==10 else "normal")
            a.add_patch(Rectangle((x-.178,y-.127),.356,.062,color="#E3E9EC",lw=0))
            if n:
                a.add_patch(Rectangle((x-.178,y-.127),.0356*n,.062,color=c,lw=0))
    a.plot([xs[0]+.232]*2,[.38,1.87],lw=.8,color=GREY)
    txt(f,1.64,.159,"10 photos, 2 slots per writer after printing",fontsize=7.8,color=GREY)
    ax=axes(f,4.02,.47,2.741,1.361)
    low=max(0.,10*(np.floor(series.to_numpy().min()/10.)-1))
    ax.set(xlim=(-.15,5.17),ylim=(low,104),xticks=np.arange(6),xticklabels=w)
    loc=MaxNLocator(nbins=5,steps=[1,2,2.5,5,10])
    yt=loc.tick_values(low,100)
    ax.set_yticks(yt[(yt>=low)&(yt<=100)])
    ax.set_ylabel("Failure recall (%)",fontsize=8.2,labelpad=3)
    ax.grid(axis="y",color=LIGHT,lw=.5)
    ax.axvspan(4.86,5.14,color="#EEF3F5",lw=0,zorder=0)
    for name,marker,c,style in zip(rule,symbols,colors,["-","--","-."]):
        ax.plot(range(6),series.loc[name],color=c,ls=style,marker=marker,lw=1.28,
                ms=5.25 if name=="blank" else 4.3,mec=c,mfc="white" if name=="blank" else c,mew=1.)
    txt(f,5.39,.082,"Number of writers",fontsize=8.2)
    save(f,"reuse")


def two_fits(art=None):
    """Show the four original strips and their centered, aspect-preserving copies."""
    art=Path(__file__).resolve().parent/"assets" if art is None else art
    box=np.split(plt.imread(art/"writer-strips.png"),5,axis=0)[1:]
    fit=np.split(plt.imread(art/"fit-strips.png"),4,axis=0)
    row=read("fit_patches").query('word=="paper"').sort_values("writer").head(4)
    assert list(row.writer)==[52,53,57,58]
    assert (row.box_w==135).all() and (row.box_h==37).all() and (row.height==37).all()
    fig=plt.figure(figsize=(W,1.08))
    for j,tag in enumerate(["Box","Fit"]):
        y=.685-.446*j
        txt(fig,.655,y,tag,ha="right",size=9.0,weight="bold",color=(GREY,BLUE)[j])
        for i,pix in enumerate((box,fit)[j]):
            assert pix.shape[:2]==(45,147)
            x=1.47+i*1.537
            a=axes(fig,x-.665,y-.665*45/147,1.33,1.33*45/147)
            a.imshow(pix,interpolation="none")
            a.set_axis_off()
            a.add_patch(Rectangle((.75,.75),144.5,42.5,fill=False,lw=.65,ec=(LIGHT,"#8DB1C8")[j]))
            if j==0:
                txt(fig,x,.998,f"W{i+1}",size=8.4,weight="bold")
    save(fig,"two-fits")


def weighting():
    """One column per quantity. The order and denominators stay visible."""
    a=read("weight_counts").query('dataset=="box"').set_index("model").loc[list(MODELS)]
    m=read("weight_recall").query('dataset=="box" and omitted=="none"').iloc[0]
    gains=100*a.gain_tier.to_numpy()
    totals=a.failures.to_numpy()
    net=a.net_tier.to_numpy()
    np.testing.assert_allclose(gains*totals/100,net,atol=2.e-10,rtol=0)
    assert abs(net.sum()-m.net_tier)<1.e-9 and totals.sum()==m.failures
    f=plt.figure(figsize=(W,2.22))
    titles=["(a)  Recall gain","(b)  All failures","(c)  Extra hits"]
    notes=["percentage points","per encoder","print minus F+B"]
    xs=[.81,2.925,4.94]
    widths=[1.78,1.65,1.85]
    xsums=[x+w/2 for x,w in zip(xs,widths)]
    y0=.45
    height=1.335
    for i,vals in enumerate((gains,totals,net)):
        a1=axes(f,xs[i],y0,widths[i],height)
        left=min(0,vals.min())
        right=vals.max()
        span=right-left
        lim=(left-span*.47 if i!=1 else 0,right+span*(.47 if i!=1 else .48))
        a1.set(xlim=lim,ylim=(5.5,-.5))
        a1.set_axis_off()
        txt(f,xsums[i],2.11,titles[i],weight="bold",size=8.75)
        txt(f,xsums[i],1.91,notes[i],color=GREY,size=7.55)
        a1.vlines(0,-.45,5.45,color=GREY,lw=.55)
        for j,(model,v) in enumerate(zip(MODELS,vals)):
            y=y0+height*(5.5-j)/6
            if not i:
                txt(f,.73,y,NAMES[model],ha="right",fontsize=7.85)
            color=GREY if i==1 else BLUE if v>=0 else ORANGE
            if i==1:
                a1.barh(j,v,height=.44,color="#738A9B",edgecolor="none")
                text=f"{v:,}"
            else:
                a1.hlines(j,0,v,color=color,lw=1.5)
                a1.plot(v,j,"o" if v>=0 else "s",ms=4.2 if v>=0 else 4,mew=.9,
                        mec=color,mfc=color if v>=0 else "white")
                text=(f"{v:+.2f}" if i==0 else f"{v:+.0f}").replace("-","−")
            a1.annotate(text,(v,j),xytext=(5 if v>=0 else -5,0),textcoords="offset points",
                        ha="left" if v>=0 else "right",va="center",fontsize=7.4,color=INK)
    a2=axes(f,0,0,W,2.22)
    a2.set(xlim=(0,W),ylim=(0,2.22))
    a2.set_axis_off()
    a2.plot([.02,W-.02],[.39,.39],color=LIGHT,lw=.85)
    ag=100*m.model_gain_tier
    pg=100*m.pool_gain_tier
    for x,s in zip(xsums,[f"Mean  {ag:+.2f} points",f"Total  {totals.sum():,}",f"{net.sum():+.0f} hits  ({pg:+.2f} points)"]):
        txt(f,x,.195,s.replace("-","−"),weight="bold",size=8.05,color=INK)
    save(f,"weighting")


def components():
    # Same point estimates for both clustering axes. The plot uses word intervals.
    frame = read("component_intervals")
    delta = read("component_balance")
    assert frame.undefined.max() == delta.undefined.max() == 0
    single = frame[frame.cluster.eq("word")].set_index(["dataset","target","mode","part","side"])
    diff = delta[delta.cluster.eq("word")].set_index(["dataset","target","mode"])
    f = plt.figure(figsize=(W,2.67))
    layout = ((1.33,1.69,(-9,36),[-5,5,15,25,35],"(a)  Flag priority"),
              (3.27,1.45,(-10,10),[-10,-5,0,5,10],"(b)  Score order"),
              (5.02,1.76,(-9,36),[-5,5,15,25,35],"(c)  Loss in (a) − (b)"))
    for j,(start,width,limits,ticks,label) in enumerate(layout):
        a = axes(f,start,.46,width,1.71)
        a.set(xlim=limits,ylim=(5.54,-.54),xticks=ticks,yticks=[])
        a.spines["left"].set_visible(False)
        a.set_title(label,fontsize=8.25,pad=4)
        a.axvline(0,linewidth=.85,color=GREY,zorder=1)
        for num in (1.5,3.5):
            a.axhline(num,linewidth=.6,color=LIGHT,zorder=1)
        a.set_xlabel(("T − B  (points)","P − T  (points)","Paired difference  (points)")[j],size=7.8)
        for g,target in enumerate(("initial","vl","smol")):
            mode = "individual" if target == "initial" else "aggregate"
            for i,ds in enumerate(DS):
                y = 2*g+i
                if j == 0:
                    uy = .46 + 1.71*(5.54-y)/6.08
                    if not i:
                        txt(f,.026,uy-.141,("Six","Qwen","SmolVLM")[g],size=7.5,ha="left",weight="bold")
                    txt(f,1.218,uy,ds.upper(),size=7.3,ha="right",color=GREY)
                if j < 2:
                    part = ("tier","score")[j]
                    for side,dy,color,shape,face in [("own",-.157,BLUE,"o",BLUE),("borrowed",.157,ORANGE,"s","white")]:
                        r = single.loc[ds,target,mode,part,side]
                        assert limits[0] < r.low_pp <= r.effect_pp <= r.high_pp < limits[1]
                        a.plot([r.low_pp,r.high_pp],[y+dy]*2,color=color,lw=1.25,zorder=2)
                        a.plot(r.effect_pp,y+dy,marker=shape,color=color,ms=4,mfc=face,mew=.9,zorder=3)
                else:
                    r = diff.loc[ds,target,mode]
                    assert limits[0] < r.low_pp <= r.difference_pp <= r.high_pp < limits[1]
                    a.plot([r.low_pp,r.high_pp],[y,y],color=TEAL,lw=1.4,zorder=2)
                    a.plot(r.difference_pp,y,marker="D",color=TEAL,mec="white",ms=5,mew=.55,zorder=3)
    handles = []
    for color,shape,face,name in [(BLUE,"o",BLUE,"Own scores"),(ORANGE,"s","white","Borrowed scores"),
                                   (TEAL,"D",TEAL,"Excess loss of flag priority")]:
        handles.append(Line2D([],[],color=color,marker=shape,lw=1.15,ms=4.45,mfc=face,mew=.9,label=name))
    f.legend(handles=handles,loc="upper center",ncol=3,bbox_to_anchor=(.527,1.013),
             borderpad=.28,columnspacing=2.35,handletextpad=.67,fontsize=8.05)
    save(f,"components")


def live_calls():
    """After the common blank pass, separate print calls from paid handwritten outcomes."""
    table=read('direct_summary').set_index(['setting','rule'])
    methods=('blank','partial','full','direct')
    f=plt.figure(figsize=(W,2.45))
    handles=[Rectangle((0,0),1,1,facecolor=BLUE,edgecolor=BLUE,label='Print calls'),
             Rectangle((0,0),1,1,facecolor='white',edgecolor=ORANGE,hatch='////',label='Handwritten calls')]
    f.legend(handles=handles,loc='upper center',ncol=2,bbox_to_anchor=(.53,1.011),
             borderpad=.3,columnspacing=2.7,handletextpad=.6,fontsize=8.25)
    for j,ds in enumerate(DS):
        a=axes(f,.67+j*3.46,.475,2.53,1.38)
        a.set(xlim=(0,1740),ylim=(-.56,3.52),xticks=(0,500,1000,1500),yticks=[3,2,1,0])
        a.set_yticklabels([n.title() for n in methods])
        a.tick_params(axis='y',length=0)
        a.grid(axis='x',lw=.5,color=LIGHT)
        a.spines['left'].set_visible(False)
        a.set_title(('(a)  ' if j==0 else '(b)  ')+DSNAME[ds],pad=5.0)
        a.set_xlabel('Calls after the blank check')
        for k,rule in enumerate(methods):
            z=table.loc[ds,rule]
            assert z.min_hits==z.max_hits and z.rank_calls+z.review_calls==z.calls
            y=3-k
            a.barh(y,z.rank_calls,height=.52,color=BLUE,linewidth=0,zorder=2)
            a.barh(y,z.review_calls,left=z.rank_calls,height=.52,facecolor='white',
                   edgecolor=ORANGE,hatch='////',lw=.8,zorder=3)
            a.text(z.calls+38,y,str(int(z.min_hits))+' hits',ha='left',va='center',
                   color=INK,size=7.8,weight='bold',clip_on=False,
                   bbox=dict(fc='white',ec='none',pad=.25))
    save(f,'live-calls')

def new_panel():
    """Fixed per-model choices and measured recall at equal model calls."""
    selected=read('second_policies').set_index(['model','rule'])
    before=read('second_choice').set_index(['model','rule'])
    f=plt.figure(figsize=(W,2.67))
    x0=.815
    names=['Blank','First','Print','Tier']
    labels=[NAMES[m] for m in MODELS]
    for j,source in enumerate((before,selected)):
        left=x0+3.175*j
        a=axes(f,left,.065,2.845,2.12)
        a.set_xlim(0,4)
        a.set_ylim(6,0)
        a.set_xticks(np.arange(4)+.5,names)
        a.xaxis.tick_top()
        a.set_yticks(np.arange(6)+.5,labels if not j else ['']*6)
        a.tick_params(axis='both',length=0,labelsize=8.2,pad=4)
        for spine in a.spines.values():
            spine.set_visible(False)
        a.set_title(['(a)  Earlier photos, two layouts','(b)  New photos and writers'][j],pad=6.8,size=8.95)
        for i,key in enumerate(MODELS):
            for k,name in enumerate(names):
                rule=name.lower()
                v=source.loc[key,rule]['mean' if not j else 'recall']*100
                pick=before.loc[key,rule].chosen==1
                color=mpl.colormaps['Blues'](.10+.88*v/100)
                a.add_patch(Rectangle((k+.016,i+.019),.97,.96,lw=0,fc=color))
                if pick:
                    for width,edge in ((2.45,'white'),(1.10,INK)):
                        a.add_patch(Rectangle((k+.059,i+.095),.882,.810,lw=width,ec=edge,fill=False))
                a.text(k+.5,i+.5,f'{v:.1f}',va='center',ha='center',
                       size=8.55,weight='bold' if pick else 'normal',color='white' if v>=60 else '#0b1924')
    save(f,'new-panel')


def panel_intervals():
    """The same seven planned differences under each averaging convention."""
    ci=read('second_intervals').set_index(['averaging','axis','left','right'])
    contrasts=[(a,b) for a in ['pick','print'] for b in ['blank','first','print','tier'] if a!=b]
    f=plt.figure(figsize=(W,3.04))
    end=max(5,int(np.ceil(100*max(abs(ci.low.min()),abs(ci.high.max()))/5))*5)
    step=5 if end<=15 else 10 if end<=30 else 20
    for j,method in enumerate(['mean','pooled']):
        a=axes(f,1.22+2.99*j,.485,2.49,1.985)
        a.set(xlim=(-end*1.08,end*1.08),ylim=(6.62,-.55),yticks=np.arange(7),
              xticks=np.arange(-int(end/step)*step,int(end/step)*step+.01,step))
        a.set_yticklabels([l.title()+' − '+r.title() for l,r in contrasts] if j==0 else ['']*7)
        a.spines['left'].set_visible(False)
        a.tick_params(axis='y',length=0,labelsize=7.85,pad=4.2)
        a.set_title(['(a)  Equal weight per model','(b)  Equal weight per failure'][j],pad=5.6,size=8.9)
        a.grid(axis='x',color=LIGHT,lw=.56)
        a.axvline(0,lw=1.05,color=GREY)
        a.axhline(3.5,lw=.62,color=GREY,ls=':')
        a.set_xlabel('Recall difference (points)')
        for i,(l,r) in enumerate(contrasts):
            for axis,color,mark,dy in [('object',BLUE,'o',-.119),('word',ORANGE,'s',.119)]:
                q=ci.loc[method,axis,l,r]
                a.plot([q.low*100,q.high*100],[i+dy]*2,color=color,lw=1.32)
                a.plot(q.estimate*100,i+dy,marker=mark,mfc=color if mark=='o' else 'white',mec=color,
                       ms=4.1,lw=0,mew=.87)
    handles=[Line2D([],[],marker=mark,lw=1.25,color=c,mfc=c if mark=='o' else 'white',ms=4.5,
                    label=label) for mark,c,label in [('o',BLUE,'Resample classes'),('s',ORANGE,'Resample words')]]
    f.legend(handles=handles,loc='upper center',ncol=2,bbox_to_anchor=(.56,1.004),fontsize=8.3,
             borderpad=.26,columnspacing=2.8,handletextpad=.65)
    save(f,'panel-intervals')


def run():
    global CACHE, RES, OUT, QA
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--out",type=Path,default=Path("paper/figures"))
    p.add_argument("--qa",type=Path)
    p.add_argument("--charts-only",action="store_true",help="Skip the five figures requiring SCAM images.")
    args=p.parse_args()
    CACHE, RES, OUT, QA = args.cache,args.results,args.out,args.qa
    budgets()
    order_limits()
    matching()
    worked_search()
    sweep()
    tradeoff()
    opacity_map()
    initial_cost()
    exact_filter()
    filter_gap()
    wall_time()
    allowance()
    filter_clock()
    lettering()
    shortlist()
    score_matrix()
    components()
    writer_rank()
    writer_shifts()
    reuse()
    two_fits()
    weighting()
    live_calls()
    new_panel()
    panel_intervals()
    if not args.charts_only:
        hero()
        counterexample()
        fixed_card()
        placement()
        move_example()


if __name__=="__main__":
    run()

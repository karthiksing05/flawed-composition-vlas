"""Figure 5 (fig:arch): architecture schematic. Usage: python fig_arch.py OUT.pdf [OUT.png]
Coordinates are page pixels of the reference render (y down)."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["pdf.fonttype"] = 42
W, H = 674, 353
X0, Y0 = 78, 92
fig = plt.figure(figsize=(6.75, 6.75 * H / W))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(X0, X0 + W); ax.set_ylim(Y0 + H, Y0); ax.axis("off")
RED, NAVY, BLUE = "#d03030", "#1a3a7a", "#1f4e9c"
TAN, LB, GR = "#efe6cf", "#c5d9ee", "#e4e4e4"
FS = 5.0

def box(x0, y0, x1, y1, fc="white", ec="#777", lw=0.8, ls="-", rnd=2, title=None, body=None, tc="black", fs=FS):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={rnd}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if title and body:
        n = body.count("\n") + 1
        ax.text(cx, cy - 4 * n, title, ha="center", va="center", fontsize=fs, fontweight="bold", zorder=3)
        ax.text(cx, cy + 5, body, ha="center", va="center", fontsize=fs, zorder=3, linespacing=1.25)
    elif title:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=fs, color=tc, zorder=3, linespacing=1.25)

def arrow(p, q, c="black", lw=0.9, ms=6, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=4))

def tag(x, y, s):
    w = 7 * len(s) + 6
    ax.add_patch(Rectangle((x - w / 2, y - 6), w, 12, fc=RED, ec="none", zorder=4))
    ax.text(x, y, s, color="white", ha="center", va="center", fontsize=5, fontweight="bold", zorder=5)

def txt(x, y, s, c="black", ha="center", fs=FS):
    ax.text(x, y, s, color=c, ha=ha, va="center", fontsize=fs, linespacing=1.25, zorder=3)

def panel(dx, left):
    fr_fc = TAN if left else GR
    # chunk, expert, prefix
    box(164 + dx, 124, 294 + dx, 148, title="10 x 7-D chunk")
    if left:
        box(164, 162, 294, 208, fc=TAN, title="action expert", body="18 layers, flow\nmatching")
        box(164, 246, 294, 308, fc=TAN, title="VLM prefix", body="18 layers\n+ language tokens")
    else:
        box(164 + dx, 162, 294 + dx, 208, fc=LB, ec=BLUE, lw=1.0, title="action expert", body="18 layers; keeps\nthe motor skill")
        box(164 + dx, 246, 294 + dx, 308, fc=GR, title="VLM prefix", body="18 layers, frozen\n+ language tokens")
    arrow((229 + dx, 162), (229 + dx, 148))
    arrow((229 + dx, 246), (229 + dx, 208), c=BLUE, lw=2.6, ms=7)
    txt(221 + dx, 226, "expert reads prefix\nat layer 14\n(descriptive)", c=BLUE, ha="right")
    box(233 + dx, 318, 294 + dx, 336, fc=GR, title="SigLIP")
    box(164 + dx, 383, 224 + dx, 408, title="language")
    box(232 + dx, 383, 294 + dx, 408, title="images\n(2 views)")
    box(314 + dx, 383, 381 + dx, 408, ec="#999", ls=(0, (2, 2)), title="state:\nnot read", tc="#888")
    ax.text(303 + dx, 396, "x", color="#888", ha="center", va="center", fontsize=7, fontweight="bold", zorder=3)
    arrow((294 + dx - 31, 318), (294 + dx - 31, 308))
    if left:
        arrow((194, 383), (194, 308)); arrow((263, 383), (263, 336))
    else:
        box(164 + dx, 339, 224 + dx, 372, fc="white", ec=NAVY, lw=1.4, title="parse +\nresolver R")
        box(232 + dx, 339, 294 + dx, 372, fc="white", ec=NAVY, lw=1.4, title="pose\nmemory M")
        arrow((194 + dx, 383), (194 + dx, 372)); arrow((263 + dx, 383), (263 + dx, 372))
        arrow((194 + dx, 339), (194 + dx, 308)); arrow((263 + dx, 339), (263 + dx, 336))

# left panel
txt(80, 101, "Standard π0.5", ha="left", fs=6.4); ax.texts[-1].set_fontweight("bold")
txt(423, 101, "With explicit modules (servo-kept policy)", ha="left", fs=6.4); ax.texts[-1].set_fontweight("bold")
ax.plot([415, 415], [95, 418], color="#ccc", lw=0.6)
for y, s in [(134, "(a) grasp"), (167, "(b) carry"), (199, "(c) release")]:
    txt(82, y, s, ha="left")
arrow((158, 140), (158, 206), c="#888", lw=0.7, ms=5)
panel(0, True)
tag(338, 135, "F2"); arrow((329, 135), (298, 135), c=RED, lw=0.7, ms=5)
tag(338, 168, "F1m")
tag(338, 200, "F1"); arrow((329, 200), (298, 200), c=RED, lw=0.7, ms=5)
txt(361, 238, "no separate\ncomponent for\nwhere the arm\ngoes", c=RED, ha="left")
tag(110, 355, "F7"); arrow((124, 355), (190, 355), c=RED, lw=0.7, ms=5)
txt(110, 378, "no relation\nstep", c=RED)
tag(338, 355, "F6"); arrow((329, 355), (296, 355), c=RED, lw=0.7, ms=5)
txt(396, 351, "no memory\nacross queries", c=RED)

# right panel
panel(343, False)
tag(451, 349, "F7"); arrow((463, 349), (505, 349), c=RED, lw=0.7, ms=5)
txt(449, 369, "returns if\nR removed", c=RED)
tag(680, 349, "F6"); arrow((671, 349), (640, 349), c=RED, lw=0.7, ms=5)
txt(718, 349, "returns if\nM removed", c=RED)
box(658, 124, 750, 172, ec=NAVY, lw=1.4, rnd=6,
    title="where-module\n(servo): owns\ncarry xy, release\ngate; W2: grip\nclosed")
tag(690, 113, "F1"); tag(716, 113, "F1m")
arrow((658, 135), (638, 135), c=NAVY, lw=1.0, ms=5)
txt(708, 205, ".878", c=BLUE, ha="left")
arrow((700, 233), (700, 173), c=NAVY, lw=1.6, ms=6)
box(658, 233, 750, 288, ec=NAVY, lw=1.4, rnd=6, title="role channel:\ntarget - (eef\n+ in-hand)")
arrow((658, 262), (637, 197), c=NAVY, lw=0.9, ms=5, ls=(0, (2, 2)), rad=-0.3)
txt(703, 311, "dotted: state token,\nshare −.007", c=NAVY)

# legend
ly = 430
def leg(x, label, **kw):
    kw2 = dict(fc="white", ec="#777", lw=0.8); kw2.update(kw)
    ax.add_patch(Rectangle((x, ly - 5), 16, 10, zorder=2, **kw2)); txt(x + 21, ly, label, ha="left")
leg(88, "frozen weights", fc=GR)
leg(172, "released weights", fc=TAN)
leg(268, "trained expert", fc=LB, ec=BLUE)
leg(358, "new module", ec=NAVY, lw=1.4)
ax.add_patch(Rectangle((452, ly - 5), 10, 10, fc=RED, ec="none")); txt(457, ly, "F", c="white", fs=5)
txt(467, ly, "failure site", ha="left")
leg(530, "input not read", ls=(0, (2, 2)), ec="#999")
arrow((622, ly), (642, ly), c=BLUE, lw=2.0, ms=6); txt(646, ly, "probe share", ha="left")

fig.savefig(sys.argv[1])
if len(sys.argv) > 2:
    fig.savefig(sys.argv[2], dpi=250)

"""Simplified figures for the presentation (large fonts, one message per figure).

Run after the three notebooks, from this folder:  python slide_figures.py
Reads data/processed/ and data/interim/, writes reports/figures/slides/.
"""
import os

import ezdxf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
from shapely.ops import unary_union

import helpers as H
import plot_style as ps

OUT = "reports/figures/slides"
DXF_DIR = "data/raw/dxf"
os.makedirs(OUT, exist_ok=True)

ps.set_style()
plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13,
                     "legend.fontsize": 12, "axes.titlesize": 14})
ERROR = "#c8332b"     # same red as the numbers on the slides
TRACK = "#ecebe7"

df = pd.read_csv("data/processed/parts_dataset.csv")
val = pd.read_csv("data/interim/feature_validation.csv")
CUST = ps.CUSTOMERS
BRANCH = {c: c.split("(")[1].rstrip(")") for c in CUST}       # short legend labels
LABEL = dict(zip(CUST, ["AutoParts Berlin", "AutoParts Munich", "MetalForm", "PrecisionCut", "TechFab"]))


def dxf(n):
    return os.path.join(DXF_DIR, f"Geo ({n}).DXF")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200, bbox_inches="tight", facecolor=ps.SURFACE)
    plt.close(fig)


def drawing(n, name=None):
    """Tight crop of one part (blue = part, red = holes), transparent background."""
    p = dxf(n)
    x0, y0, x1, y1 = unary_union(H.load_cut_lines(p)).bounds
    w, h = x1 - x0, y1 - y0
    fig, ax = plt.subplots(figsize=(4.0, max(4.0 * h / w, 0.25)))
    H.plot_dxf(p, ax=ax, show_contours=True)
    ax.set_title("")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(x0 - 0.01 * w, x1 + 0.01 * w)
    ax.set_ylim(y0 - 0.01 * w, y1 + 0.01 * w)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(os.path.join(OUT, (name or f"part_{n}") + ".png"), dpi=250, transparent=True,
                bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


# 1. Errors of the provided code ---------------------------------------------------------
errors = pd.Series({
    "Bounding box": (val.area_orig / val.area_header - 1).abs().gt(0.01).sum(),
    "Cutting length": (val.length_orig / val.length_new - 1).abs().gt(0.01).sum(),
    "Number of holes": (val.holes_orig != val.holes_new).sum(),
})
fig, ax = plt.subplots(figsize=(6.2, 2.9))
y = np.arange(len(errors))[::-1]
ax.barh(y, [80] * len(errors), color=TRACK, height=0.55)
ax.barh(y, errors.values, color=ERROR, height=0.55)
for yi, v in zip(y, errors.values):
    ax.text(v + 1.5, yi, f"{v} of 80 parts", va="center", fontsize=15, fontweight="bold", color=ps.INK)
ax.set_yticks(y, errors.index, fontsize=15)
ax.set_xlim(0, 80)
ax.set_xticks([])
ax.grid(False)
for side in ["left", "bottom"]:
    ax.spines[side].set_visible(False)
ax.tick_params(left=False)
save(fig, "code_errors")

# 2. Geo 1: provided vs corrected bounding box ---------------------------------------------
p = dxf(1)
r = val.set_index("file_name").loc["Geo (1).DXF"]
xs, ys = [], []
for e in ezdxf.readfile(p).modelspace():
    if e.dxftype() in ("ARC", "CIRCLE"):            # provided code: every arc as a full circle
        c, rad = e.dxf.center, e.dxf.radius
        xs += [c.x - rad, c.x + rad]; ys += [c.y - rad, c.y + rad]
    elif e.dxftype() == "LINE":
        xs += [e.dxf.start.x, e.dxf.end.x]; ys += [e.dxf.start.y, e.dxf.end.y]
x0, y0, _, _ = unary_union(H.load_cut_lines(p)).bounds
fig, ax = plt.subplots(figsize=(6.2, 4.6))
H.plot_dxf(p, ax=ax, show_contours=True)
ax.add_patch(Rectangle((min(xs), min(ys)), r.width_orig, r.height_orig, fill=False, ec=ERROR, lw=3,
                       label=f"provided code: {r.width_orig:,.0f} × {r.height_orig:,.0f} mm"))
ax.add_patch(Rectangle((x0, y0), r.width_new, r.height_new, fill=False, ec=ps.INK, lw=3,
                       label=f"corrected: {r.width_new:,.0f} × {r.height_new:,.0f} mm"))
ax.autoscale_view()
ax.set_title("")
ax.set_axis_off()
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncols=1, fontsize=14, handlelength=1.5)
save(fig, "geo1_box")

# 3. Distribution of the cutting length --------------------------------------------------
L = df.cutting_length / 1000
fig, ax = plt.subplots(figsize=(7.4, 4.3))
ax.hist(L, bins=np.logspace(np.log10(0.1), np.log10(30), 16), color=ps.ACCENT, edgecolor=ps.SURFACE, lw=1.5)
ax.set_xscale("log")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} m"))
ax.set_xticks([0.1, 0.3, 1, 3, 10, 30])
top = ax.get_ylim()[1]
ax.set_ylim(0, top * 1.45)
for v, txt, col, yy, ha, f in [(L.median(), f"median {L.median():.1f} m", ps.INK, 1.33, "right", 0.94),
                                (L.mean(), f"mean {L.mean():.1f} m", ERROR, 1.33, "left", 1.07)]:
    ax.axvline(v, color=col, lw=2.5)
    ax.text(v * f, top * yy, txt, color=col, fontsize=14, fontweight="bold", ha=ha)
ax.set_xlabel("cutting length per part (log scale)")
ax.set_ylabel("number of parts")
ax.grid(axis="x", visible=False)
save(fig, "cutting_length_hist")

# 4. Pieces ordered vs. cutting work -----------------------------------------------------
shares = pd.DataFrame({
    "Pieces ordered": df.groupby("customer").order_quantity.sum(),
    "Cutting work": df.groupby("customer").total_cutting_length_m.sum(),
}).reindex(CUST)
shares = 100 * shares / shares.sum()
fig, ax = plt.subplots(figsize=(11.5, 2.9))
left = np.zeros(2)
for c in CUST:
    v = shares.loc[c].to_numpy()
    ax.barh([1, 0], v, left=left, height=0.62, color=ps.COLORS[c], edgecolor=ps.SURFACE, lw=2.5, label=LABEL[c])
    for k, (x, w) in enumerate(zip(left, v)):
        if w >= 6:
            ax.text(x + w / 2, 1 - k, f"{w:.0f} %", ha="center", va="center", fontsize=16, fontweight="bold",
                    color=ps.TEXT_ON[c])
    left += v
ax.set_yticks([1, 0], shares.columns, fontsize=16)
ax.set_xlim(0, 100)
ax.set_xticks([])
ax.grid(False)
for side in ["left", "bottom"]:
    ax.spines[side].set_visible(False)
ax.tick_params(left=False)
ax.legend(ncols=5, loc="lower left", bbox_to_anchor=(0, 1.02, 1, 0.2), mode="expand", fontsize=14, handlelength=1, frameon=False)
save(fig, "workload")

# 5. Cutting length vs. bounding-box area ------------------------------------------------
x, y = np.log10(df.bbox_area / 1e6), np.log10(df.cutting_length / 1000)
b, a = np.polyfit(x, y, 1)
r2 = 1 - ((y - (a + b * x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
fig, ax = plt.subplots(figsize=(6.6, 4.9))
for c in CUST:
    q = df[df.customer == c]
    ax.scatter(q.bbox_area / 1e6, q.cutting_length / 1000, s=60, color=ps.COLORS[c], marker=ps.MARKERS[c],
               edgecolor=ps.SURFACE, lw=1, zorder=3)
xs_ = np.logspace(x.min(), x.max(), 50)
ax.plot(xs_, 10 ** (a + b * np.log10(xs_)), color=ps.INK_2, lw=2, label=f"trend (R² = {r2:.2f})")
for n, dx, dy in [(4, 12, -16), (24, -70, 8)]:
    q = df.set_index("file_no").loc[n]
    ax.scatter(q.bbox_area / 1e6, q.cutting_length / 1000, s=260, facecolor="none", edgecolor=ps.INK, lw=2, zorder=4)
    ax.annotate(f"Geo {n}", (q.bbox_area / 1e6, q.cutting_length / 1000), xytext=(dx, dy), textcoords="offset points",
                fontsize=14, fontweight="bold")
ax.set_xscale("log"); ax.set_yscale("log")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_xlabel("size: bounding-box area [m²]")
ax.set_ylabel("cutting length per part [m]")
leg = ps.customer_legend(ax, loc="lower right", fontsize=12)
for t, c in zip(leg.get_texts(), CUST):
    t.set_text(LABEL[c])
ax.add_artist(leg)
ax.legend(loc="upper left", fontsize=12)
save(fig, "size_vs_length")

# 6. PCA: size and holes ----------------------------------------------------------------
F = ["bbox_long_side", "bbox_short_side", "cutting_length", "n_holes"]
X = np.log10(df[F].assign(n_holes=df.n_holes + 1))
X = (X - X.mean()) / X.std()
U, S, Vt = np.linalg.svd(X.to_numpy(), full_matrices=False)
explained = S ** 2 / (S ** 2).sum()
scores = X.to_numpy() @ Vt.T
scores[:, 0] *= np.sign(Vt[0].sum())
scores[:, 1] *= np.sign(Vt[1, F.index("n_holes")])
fig, ax = plt.subplots(figsize=(6.6, 4.9))
for c in CUST:
    m = (df.customer == c).to_numpy()
    ax.scatter(scores[m, 0], scores[m, 1], s=60, color=ps.COLORS[c], marker=ps.MARKERS[c], edgecolor=ps.SURFACE, lw=1,
               zorder=3)
ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel("smaller   ←   SIZE   →   larger", fontsize=15)
ax.set_ylabel("fewer   ←   HOLES   →   more", fontsize=15)
leg = ps.customer_legend(ax, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=12)
for t, c in zip(leg.get_texts(), CUST):
    t.set_text(LABEL[c])
save(fig, "pca")

# 7. Piercings per metre by customer ----------------------------------------------------
pm = df.groupby("customer").pierces_per_m.median().sort_values()
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.barh(range(len(pm)), pm.values, color=[ps.COLORS[c] for c in pm.index], height=0.6)
for i, v in enumerate(pm.values):
    ax.text(v + 0.12, i, f"{v:.1f}", va="center", fontsize=15, fontweight="bold")
ax.set_yticks(range(len(pm)), [LABEL[c] for c in pm.index], fontsize=14)
ax.set_xlabel("piercings per metre of cutting (median)")
ax.set_xlim(0, pm.max() * 1.18)
ax.grid(axis="y", visible=False)
ax.tick_params(left=False)
save(fig, "pierces_per_m")

# 8. Drawings used on the slides ----------------------------------------------------------
Z = np.log10(df[["bbox_long_side", "bbox_short_side", "cutting_length"]]).assign(n_holes=np.log10(df.n_holes + 1))
Z = (Z - Z.mean()) / Z.std()
for c in CUST:                    # typical part = closest to the customer's median profile (as in 2-EDA.ipynb)
    idx = df.index[(df.customer == c) & ~df.is_imputed]
    best = ((Z.loc[idx] - Z.loc[idx].median()) ** 2).sum(axis=1).idxmin()
    drawing(df.file_no[best], "typical_" + BRANCH[c].lower())
for n in [1, 2, 4, 24, 54]:
    drawing(n)
print("slide figures written to", OUT)

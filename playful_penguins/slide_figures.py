"""Simplified figures for the presentation (large fonts, one message per figure).

Run after the notebooks, from this folder:  python slide_figures.py
Reads data/processed/ and data/interim/, writes reports/figures/slides/.
"""
import os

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
os.makedirs(OUT, exist_ok=True)
ps.set_style()
plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13,
                     "legend.fontsize": 12, "axes.titlesize": 14})
RED = "#c8332b"      # same red as the numbers on the slides
TRACK = "#ecebe7"

df = pd.read_csv("data/processed/parts_dataset.csv")
val = pd.read_csv("data/interim/feature_validation.csv").set_index("file_name")
parts = df.set_index("file_no")
CUST = ps.CUSTOMERS
LABEL = dict(zip(CUST, ["AutoParts Berlin", "AutoParts Munich", "MetalForm", "PrecisionCut", "TechFab"]))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200, bbox_inches="tight", facecolor=ps.SURFACE)
    plt.close(fig)


def bar_chart_frame(ax):
    """Bars without axis, grid and ticks (the values are written on the bars)."""
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(left=False)


def drawing(n, name=None):
    """Tightly cropped drawing of one part on a transparent background."""
    path = H.dxf_path(n)
    x0, y0, x1, y1 = unary_union(H.load_cut_lines(path)).bounds
    w, h = x1 - x0, y1 - y0
    fig, ax = plt.subplots(figsize=(4.0, max(4.0 * h / w, 0.25)))
    H.plot_dxf(path, ax=ax, title="", show_contours=True)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(x0 - 0.01 * w, x1 + 0.01 * w)
    ax.set_ylim(y0 - 0.01 * w, y1 + 0.01 * w)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(os.path.join(OUT, (name or f"part_{n}") + ".png"), dpi=250, transparent=True,
                bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


# 1. How many parts the provided code got wrong
errors = pd.Series({
    "Bounding box": ((val.area_orig / val.area_header - 1).abs() > 0.01).sum(),
    "Cutting length": ((val.length_orig / val.length_new - 1).abs() > 0.01).sum(),
    "Number of holes": (val.holes_orig != val.holes_new).sum(),
})
fig, ax = plt.subplots(figsize=(6.2, 2.9))
y = np.arange(len(errors))[::-1]
ax.barh(y, 80, color=TRACK, height=0.55)
ax.barh(y, errors.values, color=RED, height=0.55)
for yi, v in zip(y, errors.values):
    ax.text(v + 1.5, yi, f"{v} of 80 parts", va="center", fontsize=15, fontweight="bold", color=ps.INK)
ax.set_yticks(y, errors.index, fontsize=15)
ax.set_xlim(0, 80)
bar_chart_frame(ax)
save(fig, "code_errors")

# 2. Geo 1: provided vs. corrected bounding box
path = H.dxf_path(1)
r = val.loc["Geo (1).DXF"]
px0, py0, _, _ = H.get_provided_bbox(path)
x0, y0, _, _ = unary_union(H.load_cut_lines(path)).bounds
fig, ax = plt.subplots(figsize=(6.2, 4.6))
H.plot_dxf(path, ax=ax, title="", show_contours=True)
ax.add_patch(Rectangle((px0, py0), r.width_orig, r.height_orig, fill=False, ec=RED, lw=3,
                       label=f"provided code: {r.width_orig:,.0f} × {r.height_orig:,.0f} mm"))
ax.add_patch(Rectangle((x0, y0), r.width_new, r.height_new, fill=False, ec=ps.INK, lw=3,
                       label=f"corrected: {r.width_new:,.0f} × {r.height_new:,.0f} mm"))
ax.autoscale_view()
ax.set_axis_off()
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=14, handlelength=1.5)
save(fig, "geo1_box")

# 3. Distribution of the cutting length
L = df.cutting_length / 1000
fig, ax = plt.subplots(figsize=(7.4, 4.3))
ax.hist(L, bins=np.arange(0, np.ceil(L.max()) + 1, 1.0), color=ps.ACCENT, edgecolor=ps.SURFACE, lw=1.5)
ax.axvline(L.median(), color=ps.INK, lw=2.5, label=f"median {L.median():.1f} m")
ax.axvline(L.mean(), color=RED, lw=2.5, label=f"mean {L.mean():.1f} m")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} m"))
ax.set_xlim(0, np.ceil(L.max()) + 1)
ax.set_xlabel("cutting length per part")
ax.set_ylabel("number of parts")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right", fontsize=15)
save(fig, "cutting_length_hist")

# 4. Share of pieces ordered vs. share of cutting work
by_cust = df.groupby("customer")
shares = pd.DataFrame({
    "Pieces ordered": by_cust.order_quantity.sum(),
    "Cutting work": by_cust.total_cutting_length_m.sum(),
}).reindex(CUST)
shares = 100 * shares / shares.sum()
fig, ax = plt.subplots(figsize=(11.5, 2.9))
left = np.zeros(2)
for c in CUST:
    v = shares.loc[c].to_numpy()
    ax.barh([1, 0], v, left=left, height=0.62, color=ps.COLORS[c], edgecolor=ps.SURFACE, lw=2.5, label=LABEL[c])
    for row, (x, w) in zip([1, 0], zip(left, v)):
        if w >= 6:
            ax.text(x + w / 2, row, f"{w:.0f} %", ha="center", va="center", fontsize=16, fontweight="bold",
                    color=ps.TEXT_ON[c])
    left += v
ax.set_yticks([1, 0], shares.columns, fontsize=16)
ax.set_xlim(0, 100)
bar_chart_frame(ax)
ax.legend(ncols=5, loc="lower left", bbox_to_anchor=(0, 1.02, 1, 0.2), mode="expand", fontsize=14, handlelength=1)
save(fig, "workload")

# 5. Cutting length vs. bounding-box area (log-log fit)
x, y = np.log10(df.bbox_area / 1e6), np.log10(df.cutting_length / 1000)
b, a = np.polyfit(x, y, 1)
r2 = 1 - ((y - (a + b * x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
fig, ax = plt.subplots(figsize=(6.6, 4.9))
for c in CUST:
    q = df[df.customer == c]
    ax.scatter(q.bbox_area / 1e6, q.cutting_length / 1000, s=60, color=ps.COLORS[c], marker=ps.MARKERS[c],
               edgecolor=ps.SURFACE, lw=1, zorder=3)
xs = np.logspace(x.min(), x.max(), 50)
ax.plot(xs, 10 ** (a + b * np.log10(xs)), color=ps.INK_2, lw=2, label=f"trend (R² = {r2:.2f})")
for n, dx, dy in [(4, 12, -16), (24, -70, 8)]:
    point = (parts.bbox_area[n] / 1e6, parts.cutting_length[n] / 1000)
    ax.scatter(*point, s=260, facecolor="none", edgecolor=ps.INK, lw=2, zorder=4)
    ax.annotate(f"Geo {n}", point, xytext=(dx, dy), textcoords="offset points", fontsize=14, fontweight="bold")
ax.set_xscale("log")
ax.set_yscale("log")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_xlabel("size: bounding-box area [m²]")
ax.set_ylabel("cutting length per part [m]")
ax.add_artist(ps.customer_legend(ax, labels=LABEL, loc="lower right", fontsize=12))
ax.legend(loc="upper left", fontsize=12)
save(fig, "size_vs_length")

# 6. PCA: size and holes (same computation as in 2-EDA.ipynb)
X = np.log10(df[["bbox_long_side", "bbox_short_side", "cutting_length"]]).assign(n_holes=np.log10(df.n_holes + 1))
X = (X - X.mean()) / X.std()
_, _, Vt = np.linalg.svd(X.to_numpy(), full_matrices=False)
scores = X.to_numpy() @ Vt.T
scores[:, 0] *= np.sign(Vt[0].sum())    # right = larger parts
scores[:, 1] *= np.sign(Vt[1, 3])       # up = more holes
fig, ax = plt.subplots(figsize=(6.6, 4.9))
for c in CUST:
    m = (df.customer == c).to_numpy()
    ax.scatter(scores[m, 0], scores[m, 1], s=60, color=ps.COLORS[c], marker=ps.MARKERS[c],
               edgecolor=ps.SURFACE, lw=1, zorder=3)
ax.set_xticks([])
ax.set_yticks([])
ax.set_xlabel("smaller   ←   SIZE   →   larger", fontsize=15)
ax.set_ylabel("fewer   ←   HOLES   →   more", fontsize=15)
ps.customer_legend(ax, labels=LABEL, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=12)
save(fig, "pca")

# 7. Piercings per metre by customer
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

# 8. Drawings: the most typical part of each customer (closest to its median profile, as in 2-EDA.ipynb)
for c in CUST:
    idx = df.index[(df.customer == c) & ~df.is_imputed]
    dist = ((X.loc[idx] - X.loc[idx].median()) ** 2).sum(axis=1)
    branch = c.split("(")[1].rstrip(")").lower()
    drawing(df.file_no[dist.idxmin()], "typical_" + branch)
for n in [1, 2, 4, 24, 54]:
    drawing(n)
print("slide figures written to", OUT)

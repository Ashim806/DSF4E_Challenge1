"""Shared plot settings: every customer has the same colour and marker in all figures."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cbook import boxplot_stats
from matplotlib.colors import LinearSegmentedColormap

CUSTOMERS = [
    "AutoParts AG (Berlin)",
    "AutoParts AG (Munich)",
    "MetalForm SA (Frankfurt)",
    "PrecisionCut GmbH (Stuttgart)",
    "TechFab Industries (Hamburg)",
]
SHORT = {c: c.replace(" AG", "").replace(" SA", "").replace(" GmbH", "").replace(" Industries", "")
         for c in CUSTOMERS}
COLORS = dict(zip(CUSTOMERS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
MARKERS = dict(zip(CUSTOMERS, ["o", "s", "D", "^", "v"]))
TEXT_ON = {c: "#0b0b0b" if COLORS[c] == "#eda100" else "#ffffff" for c in CUSTOMERS}  # label on a bar

SURFACE = "#ffffff"
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
ACCENT = "#2a78d6"      # single-series charts
HIGHLIGHT = "#e34948"   # marks something unusual
DIVERGING = LinearSegmentedColormap.from_list(   # correlation matrices
    "blue_grey_red", ["#184f95", "#6da7ec", "#f0efec", "#ec8a8a", "#a82e2e"])


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "font.size": 10, "lines.linewidth": 2,
    })


def clean_axes(ax):
    """Remove ticks, labels, grid and frame (for drawings of parts)."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def box_with_points(ax, values, pos, customer, rng, log=False, offset=0.0, size=30, alpha=1.0, jitter=0.18):
    """Horizontal box plot of one customer's values with every part drawn as a point.

    With log=True, box, whiskers and outliers are computed on log10(values + offset), so they match a log
    axis (use offset=1 for counts that can be 0). Outliers are drawn hollow. Returns the outlier mask.
    """
    v = np.asarray(values, dtype=float)
    t = np.log10(v + offset) if log else v
    st = boxplot_stats(t)[0]
    out = (t < st["whislo"]) | (t > st["whishi"])
    if log:
        for k in ("med", "q1", "q3", "whislo", "whishi"):
            st[k] = 10 ** st[k] - offset
    ax.bxp([st], positions=[pos], orientation="horizontal", widths=0.5, showfliers=False,
           medianprops=dict(color=INK, lw=2), boxprops=dict(color=MUTED),
           whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
    y = pos + rng.uniform(-jitter, jitter, len(v))
    ax.scatter(v[~out], y[~out], s=size, color=COLORS[customer], marker=MARKERS[customer],
               edgecolor=SURFACE, lw=0.8, alpha=alpha, zorder=3)
    ax.scatter(v[out], y[out], s=size * 1.6, facecolor="none", edgecolor=COLORS[customer],
               marker=MARKERS[customer], lw=1.6, zorder=4)
    return out


def set_scale(ax, scale):
    """'linear', 'log' or 'symlog' (log axis that also shows 0, used for counts)."""
    if scale == "symlog":
        ax.set_xscale("symlog", linthresh=1)
    else:
        ax.set_xscale(scale)


def outlier_legend_handle(text="hollow = outlier (outside the whiskers, 1.5 × IQR)"):
    return plt.Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor="none",
                      markeredgecolor=INK_2, markeredgewidth=1.6, label=text)


def customer_legend(ax, customers=CUSTOMERS, labels=None, **kw):
    """Legend with colour and marker of each customer."""
    labels = labels or SHORT
    handles = [plt.Line2D([], [], marker=MARKERS[c], color=COLORS[c], ls="", markersize=8,
                          markeredgecolor=SURFACE, label=labels[c]) for c in customers]
    return ax.legend(handles=handles, **kw)

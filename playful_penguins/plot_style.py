"""Shared plot settings so that every customer has the same colour/marker in all figures."""
import matplotlib.pyplot as plt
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
# categorical palette (validated for colour-vision deficiency); markers as second encoding
COLORS = dict(zip(CUSTOMERS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
MARKERS = dict(zip(CUSTOMERS, ["o", "s", "D", "^", "v"]))
# text placed inside a coloured fill: white, except black on yellow
TEXT_ON = {c: ("#0b0b0b" if COLORS[c] == "#eda100" else "#ffffff") for c in CUSTOMERS}

SURFACE = "#ffffff"
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
ACCENT = "#2a78d6"        # single-series charts
HIGHLIGHT = "#e34948"     # marks something unusual in a drawing or chart

# diverging blue <-> red with a neutral grey midpoint (correlation matrices)
DIVERGING = LinearSegmentedColormap.from_list(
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


def customer_legend(ax, customers=CUSTOMERS, **kw):
    """Legend with colour + marker for each customer (identity never by colour alone)."""
    handles = [plt.Line2D([], [], marker=MARKERS[c], color=COLORS[c], ls="", markersize=8,
                          markeredgecolor=SURFACE, label=SHORT[c]) for c in customers]
    return ax.legend(handles=handles, **kw)

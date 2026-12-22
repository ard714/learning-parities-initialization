"""Shared figure style (reference palette of the dataviz method; validated with
validate_palette.js: categorical slots 1-6 pass CVD/normal-vision gates on the adjacent pairlist;
ordinal blue ramp 250..700 passes monotonicity/contrast).  Four light slots are < 3:1 contrast,
so every figure is paired with a CSV table in results/tables and uses direct labels."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ORD = ["#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]          # ordinal blue (light->dark)
ORD7 = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0f4a96", "#0e3d7e"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def ordinal(n):
    if n <= 5:
        return ORD[5 - n:] if n < 5 else ORD
    return ORD7[-n:] if n <= 7 else [ORD7[int(i * 6 / (n - 1))] for i in range(n)]


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "font.size": 9.5, "axes.titlesize": 10.5,
        "axes.labelsize": 9.5, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.8,
        "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 2.0, "lines.markersize": 5.5,
        "legend.frameon": False, "legend.fontsize": 8.5, "font.family": "DejaVu Sans",
    })


def save(fig, root, name):
    d = os.path.join(root, "results", "figures"); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name)
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def end_label(ax, x, y, text, color=TEXT2, dx=4, **kw):
    ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset points", va="center",
                fontsize=8, color=color, **kw)

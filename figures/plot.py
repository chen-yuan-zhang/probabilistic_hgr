#!/usr/bin/env python3
"""Publication figure: top-k accuracy vs observation ratio,
three-stage estimator vs minimal-cost recognition (cost-difference as reference).
Renders one panel per available condition (full / partial observability).
usage: plot.py [t1|t3]   (default t1)"""
import csv, os, sys

METRIC = sys.argv[1] if len(sys.argv) > 1 else "t1"
assert METRIC in ("t1", "t3"), "metric must be t1 or t3"
KLABEL = {"t1": "Top-1", "t3": "Top-3"}[METRIC]
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

BASE = os.path.dirname(os.path.abspath(__file__))

# --- pre-validated reference-palette slots (dataviz skill) ---
C_THREE = "#2a78d6"   # slot 1 blue   : three-stage (hero)
C_COST  = "#eb6834"   # slot 8 orange : minimal cost
C_DELTA = "#898781"   # muted ink     : cost-difference (reference baseline)
INK     = "#0b0b0b"
INK2    = "#52514e"
MUTED   = "#898781"
GRID    = "#e1e0d9"
ADV     = "#2a78d6"   # advantage-region wash (three-stage hue)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
    "font.size": 11, "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.9,
    "figure.dpi": 140,
})

def load(path):
    rows = list(csv.DictReader(open(path)))
    g = lambda k: [float(r[k]) for r in rows]
    return {"x": g("bin_mid"), "cost": g("cost_" + METRIC), "delta": g("delta_" + METRIC),
            "three": g("three_" + METRIC), "n": [int(float(r["n"])) for r in rows]}

def crossover(x, a, b):
    """Persistent overtake: the point beyond which cost (b) stays >= three (a)
    through the end. Returns None if three wins at the final bin (no overtake)
    or if the crossing happens at near-zero accuracy (early-obs noise)."""
    n = len(x)
    last_a_wins = max((i for i in range(n) if a[i] >= b[i]), default=-1)
    if last_a_wins < 0 or last_a_wins == n - 1:
        return None
    i = last_a_wins
    d0, d1 = a[i] - b[i], a[i+1] - b[i+1]
    xc = x[i] if d0 == d1 else x[i] + (d0/(d0-d1))*(x[i+1]-x[i])
    if max(a[i], b[i]) < 0.5:
        return None
    return xc

def panel(ax, d, title, xmax):
    # advantage-region wash: where three-stage > minimal cost
    ax.fill_between(d["x"], d["cost"], d["three"],
                    where=[t > c for t, c in zip(d["three"], d["cost"])],
                    color=ADV, alpha=0.09, linewidth=0, zorder=1)
    # reference baseline: cost-difference (muted, dashed, thin)
    ax.plot(d["x"], d["delta"], color=C_DELTA, lw=1.6, ls=(0,(4,2)),
            marker="", zorder=3)
    # minimal cost
    ax.plot(d["x"], d["cost"], color=C_COST, lw=2.3, marker="o", ms=4.5,
            mfc="white", mec=C_COST, mew=1.4, zorder=5)
    # three-stage (hero, on top)
    ax.plot(d["x"], d["three"], color=C_THREE, lw=2.3, marker="o", ms=4.5,
            mfc="white", mec=C_THREE, mew=1.4, zorder=6)

    # crossover marker
    xc = crossover(d["x"], d["three"], d["cost"])
    if xc is not None:
        ax.axvline(xc, color=MUTED, lw=0.9, ls=":", zorder=2)
        ax.annotate(f"crossover\n{xc*100:.0f}%", xy=(xc, 0.02), xytext=(xc+0.015, 0.10),
                    fontsize=8.5, color=INK2, ha="left", va="bottom")

    # direct labels at line ends; spread offsets when the curves converge
    i_end = len(d["x"]) - 1
    close = abs(d["three"][i_end] - d["cost"][i_end]) < 0.07
    def endlabel(series, color, name, dy=0.0):
        ax.annotate(name, xy=(d["x"][i_end], series[i_end]), xytext=(6, dy),
                    textcoords="offset points", color=color, fontsize=9.5,
                    fontweight="bold", va="center")
    if close:
        hi_is_three = d["three"][i_end] >= d["cost"][i_end]
        endlabel(d["three"], C_THREE, "three-stage", dy=10 if hi_is_three else -10)
        endlabel(d["cost"],  C_COST,  "minimal cost", dy=-10 if hi_is_three else 10)
    else:
        endlabel(d["three"], C_THREE, "three-stage", dy=7)
        endlabel(d["cost"],  C_COST,  "minimal cost", dy=-3)
    endlabel(d["delta"], C_DELTA, "cost-diff.", dy=-2)

    ax.set_title(title, fontsize=11.5, color=INK, loc="left", pad=8, fontweight="bold")
    ax.set_xlabel("Observation ratio  (|observations| / |plan|)", fontsize=10.5, color=INK2)
    ax.set_xlim(0, xmax + 0.16)
    ax.set_ylim(0, 1.03)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.set_xticks([t for t in [0,0.2,0.4,0.6,0.8,1.0] if t <= xmax+0.001])
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=9.5)

full = load(os.path.join(BASE, "full_bins.csv"))
ppath = os.path.join(BASE, "partial_bins.csv")
have_partial = os.path.exists(ppath)

if have_partial:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5), sharey=True)
    panel(axes[0], full, "(a) Full observability", 1.0)
    panel(axes[1], load(ppath), "(b) Partial observability  (20% of actions unobserved)", 0.85)
    axes[0].set_ylabel(f"{KLABEL} recognition accuracy", fontsize=10.5, color=INK)
else:
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    panel(ax, full, "Full observability", 1.0)
    ax.set_ylabel(f"{KLABEL} recognition accuracy", fontsize=10.5, color=INK)
    axes = [ax]

fig.suptitle(f"HTN goal recognition ({KLABEL}): three-stage estimator vs minimal-cost  (kitchen-100)",
             fontsize=12.5, fontweight="bold", color=INK, x=0.02, ha="left", y=0.99)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = os.path.join(BASE, "figure_accuracy" + ("_top3" if METRIC == "t3" else ""))
fig.savefig(out + ".png", bbox_inches="tight", facecolor="white")
fig.savefig(out + ".pdf", bbox_inches="tight", facecolor="white")
print("wrote", out + ".png", "and .pdf", "| partial:", have_partial)

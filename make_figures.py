"""Build the manuscript's vector figures from the accompanying numerical data."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "data" / "figure_data.json").read_text(encoding="utf-8"))
OUT = ROOT / "figures"
INK, MUTED, GRID = "#172940", "#47617b", "#dbe5ee"
TEAL, BLUE, ORANGE = "#007e79", "#315caa", "#af5625"
PALE_TEAL, PALE_BLUE, PALE_ORANGE = "#e4f4f1", "#ebf1fd", "#fcf0e4"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "pdf.fonttype": 42, "figure.facecolor": "white",
})


def panel(ax, letter, label):
    ax.set_title(f"({letter})  {label}", loc="left", fontsize=10.5, fontweight="bold", pad=9)


def box(ax, x, y, width, height, label, edge=BLUE, fill=PALE_BLUE):
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0.012,rounding_size=0.025",
        edgecolor=edge, linewidth=1, facecolor=fill,
    ))
    ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=10)


def arrow(ax, start, end, color=MUTED, dashed=False, curve=0):
    ax.annotate("", end, start, arrowprops={
        "arrowstyle": "-|>", "mutation_scale": 12, "shrinkA": 1, "shrinkB": 1,
        "color": color, "linewidth": 1.3, "linestyle": "--" if dashed else "-",
        "connectionstyle": f"arc3,rad={curve}",
    })


def hinterval(ax, y, center, low, high, color, marker="o"):
    ax.errorbar(center, y, xerr=[[center-low], [high-center]], marker=marker,
                color=color, lw=1.65, ms=5, capsize=3, zorder=5)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=.10,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def mechanism():
    fig = plt.figure(figsize=(8.35, 4.65), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(.78, 1.18))
    ax = fig.add_subplot(grid[0, :])
    panel(ax, "a", "Intervene at the recovery frame")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for y, text, edge, fill in (
        (.73, "Keep native state", ORANGE, PALE_ORANGE),
        (.40, "Transplant finer state", TEAL, PALE_TEAL),
        (.07, "Restart from cold state", BLUE, PALE_BLUE)
    ):
        box(ax, .015, y, .27, .19, text, edge, fill)
        arrow(ax, (.30, y+.095), (.43, y+.095), edge)
    ax.plot([.434, .434], [.165, .825], color=MUTED, lw=1.3)
    arrow(ax, (.434, .495), (.505, .495))
    box(ax, .52, .365, .245, .26, "Replay one common\n decoded suffix", TEAL, PALE_TEAL)
    arrow(ax, (.78, .495), (.846, .495))
    box(ax, .86, .365, .115, .26, "Score\noutputs")

    ax = fig.add_subplot(grid[1, 0])
    panel(ax, "b", "Restart gain changes sign")
    ax.axhline(0, color=MUTED, lw=1, ls="--")
    for name, offset, color, marker in (("REDS", -.045, BLUE, "o"), ("DAVIS2017", .045, TEAL, "s")):
        points = DATA["restart"][name]
        x = np.array([0, 1]) + offset
        y = [p["mean"] for p in points]
        bounds = [[p["mean"]-p["low"] for p in points], [p["high"]-p["mean"] for p in points]]
        ax.errorbar(x, y, yerr=bounds, color=color, marker=marker,
                    label="DAVIS" if name == "DAVIS2017" else name,
                    lw=1.5, ms=5, capsize=3)
    ax.set(xticks=[0, 1], xticklabels=["QP 24", "QP 36"], xlim=(-.33, 1.33),
           ylim=(-.24, .63), xlabel="Quantization before recovery", ylabel="Restart MAE gain")
    ax.grid(axis="y", color=GRID)
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)
    ax = fig.add_subplot(grid[1, 1])
    panel(ax, "c", "Longer history widens the QP gap")
    durations = DATA["duration"]
    x = [int(i) for i in durations]
    tracks = np.array([list(values.values()) for values in durations.values()]).T
    ax.plot(x, tracks.T, color=BLUE, alpha=.30, marker="o", ms=2.9, lw=1)
    ax.plot(x, tracks.mean(axis=0), color=TEAL, marker="D", ms=5, lw=2.2, label="Work mean")
    ax.axhline(0, color=MUTED, ls="--", lw=1)
    ax.set(xticks=x, xlabel="History length (frames)", ylabel="MAE gap (QP 32 − QP 24)")
    ax.grid(axis="y", color=GRID)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, "mechanism")


def residual():
    fig = plt.figure(figsize=(8.35, 4.75), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(.78, 1.18), width_ratios=(.92, 1.08))
    ax = fig.add_subplot(grid[0, :])
    panel(ax, "a", "Correct the displayed frame while preserving native recurrence")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    box(ax, .018, .25, .182, .40, "Decoded RGB\n+ frame QP")
    box(ax, .28, .22, .18, .46, "Recurrent SR\nbackbone")
    box(ax, .56, .25, .20, .40, "Bounded color\n+ detail head", TEAL, PALE_TEAL)
    box(ax, .84, .25, .14, .40, "Display\noutput", TEAL, PALE_TEAL)
    for start, end in ((.216, .269), (.477, .55), (.777, .828)):
        arrow(ax, (start, .45), (end, .45))
    arrow(ax, (.455, .712), (.286, .712), color=BLUE, curve=.48)
    ax.text(.371, .93, "Native state update", ha="center", color=BLUE, fontsize=9.5)
    arrow(ax, (.11, .229), (.65, .226), color=TEAL, dashed=True, curve=.045)

    ax = fig.add_subplot(grid[1, 0])
    panel(ax, "b", "Coarse-history penalty on Mixkit")
    for y, branch in enumerate(("keep", "detail_only", "color_only", "frequency_rgb")):
        vals = DATA["mixkit"][branch]
        hinterval(ax, y, vals["mean"], vals["ci_low"], vals["ci_high"],
                  TEAL if branch in ("frequency_rgb", "color_only") else BLUE)
    ax.set(yticks=range(4), yticklabels=["Native", "Detail only", "Color only", "Full head"],
           ylim=(3.55, -.55), xlim=(.06, .40), xlabel="Penalty (RGB MAE)")
    ax.grid(axis="x", color=GRID)
    ax.xaxis.set_major_locator(MaxNLocator(5))

    nested = grid[1, 1].subgridspec(3, 1)
    for i, (name, multiplier) in enumerate((("RGB MAE gain", 1), ("LPIPS gain ×10³", 1000),
                                            ("Temporal gain", 1))):
        ax = fig.add_subplot(nested[i])
        if i == 0:
            panel(ax, "c", "Full-stream gains on 16 UGC works")
        vals = np.array(list(DATA["ugc"]["works"].values()))[:, i] * multiplier
        offsets = .20 + np.linspace(-.065, .065, len(vals))[np.argsort(np.argsort(vals)) % len(vals)]
        ax.scatter(vals, offsets, facecolors="white", edgecolors=BLUE, s=19, lw=.8, alpha=.8, zorder=4)
        v = DATA["ugc"]["summary"][i]
        hinterval(ax, -.19, *(multiplier*v[k] for k in ("mean", "ci_low", "ci_high")), TEAL, "D")
        ax.axvline(0, color=MUTED, lw=.8, ls="--")
        ax.set(ylim=(-.5, .45), yticks=[], ylabel=name)
        ax.yaxis.label.set_fontsize(8.5)
        ax.yaxis.label.set_rotation(0)
        ax.yaxis.label.set_horizontalalignment("right")
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="x", color=GRID)
    save(fig, "residual")


def transfer():
    fig = plt.figure(figsize=(8.35, 4.25), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1, .87))
    panels = (("waterloo3", "Waterloo III", BLUE, "o"), ("avt", "AVT", TEAL, "^"))
    for i, model in enumerate(("bsrgan", "edsr")):
        ax = fig.add_subplot(grid[i, 0])
        if i == 0:
            panel(ax, "a", "Adaptive projection vs. native output")
        for key, name, color, mark in panels:
            v = np.array(DATA["switches"][key]["works"][model])
            ax.scatter(v[:, 0], v[:, 1]*1000, color=color, marker=mark,
                       label=name, edgecolor="white", linewidth=.55, s=33, zorder=4)
        ax.axvline(0, color=MUTED, lw=.8, ls="--")
        ax.axhline(0, color=MUTED, lw=.8, ls="--")
        ax.set(ylabel="LPIPS gain ×10³", xlabel="RGB MAE gain")
        ax.grid(color=GRID, lw=.65)
        ax.text(.025, .94 if i == 0 else .08, model.upper(), transform=ax.transAxes,
                va="top" if i == 0 else "bottom", fontweight="bold", fontsize=10)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        if i == 0:
            ax.legend(loc="lower right", frameon=False, fontsize=8.7)
    nested = grid[:, 1].subgridspec(3, 1)
    for i, (metric, label, multiplier, limits) in enumerate((
        ("mae", "RGB MAE gain", 1, (-.085, .085)),
        ("lpips", "LPIPS gain ×10³", 1000, (-2.9, 2.9)),
        ("temporal", "Temporal gain", 1, (-.020, .183)),
    )):
        ax = fig.add_subplot(nested[i])
        if i == 0:
            panel(ax, "b", "Fixed vs. adaptive tolerance")
        ax.axvline(0, color=MUTED, lw=.8, ls="--")
        for y, (key, _, color, mark) in enumerate(panels):
            values = DATA["switches"][key]["fixed_minus_adaptive"][metric]
            hinterval(ax, y, *(value*multiplier for value in values), color, mark)
        ax.set(ylim=(1.55, -.55), yticks=[0, 1], yticklabels=[p[1] for p in panels],
               xlabel=label, xlim=limits)
        ax.grid(axis="x", color=GRID, lw=.65)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    save(fig, "transfer")


if __name__ == "__main__":
    mechanism()
    residual()
    transfer()


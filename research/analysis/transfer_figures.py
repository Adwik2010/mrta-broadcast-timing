from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import use

use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from .figures import ink, blue, red, grey, teal, purple, save
from census.analyze import NAMES


def certificate():

    from boundary.robust import T

    data = pd.read_csv("boundary/robust_data/matrix.csv", dtype={"cells": str}).set_index("id")
    groups = [[38, 145], [16, 44, 82, 196]]
    f = plt.figure(figsize=(5.28, 4.65))
    f.text(
        0.014, 0.962, "a   Starting cells for robots 0, 1 and 2", weight="bold", fontsize=8.6
    )
    for i, key in enumerate(groups[0] + groups[1]):
        row, col = divmod(i, 3)
        ax = f.add_axes([0.041 + 0.329 * col, 0.677 - 0.305 * row, 0.248, 0.253])
        ax.set(xlim=(-0.5, 7.5), ylim=(-0.5, 7.5), aspect="equal")
        ax.axis("off")
        for j in np.arange(-0.5, 8, 1):
            ax.axhline(j, color="#c5cfd4", lw=0.37)
            ax.axvline(j, color="#c5cfd4", lw=0.37)
        for x, y in T:
            ax.add_patch(Rectangle((x - 0.32, y - 0.32), 0.64, 0.64, color=ink))
        code = data.loc[key, "cells"]
        color = blue if i < 2 else red
        for k in range(3):
            x, y = map(int, code[2 * k : 2 * k + 2])
            ax.add_patch(Circle((x, y), 0.45, color=color))
            ax.text(
                x,
                y,
                str(k),
                fontsize=5.9,
                ha="center",
                va="center",
                color="white",
                weight="bold",
            )
        ax.text(
            0.5,
            -0.04,
            ("A" if i < 2 else "B") + str(i + 1 if i < 2 else i - 1) + "  " + code,
            ha="center",
            va="top",
            fontsize=7.1,
            transform=ax.transAxes,
            weight="bold",
            color=color,
        )
    f.text(
        0.014,
        0.286,
        "b   Least favorable summed gains over movement and sender orders",
        weight="bold",
        fontsize=8.1,
    )
    ax = f.add_axes([0.226, 0.073, 0.759, 0.184])
    vals = []
    for alg in ["CBAA", "ACBBA"]:
        for group, reduce in zip(groups, [min, max]):
            line = []
            for name in NAMES:
                cols = [c for c in data if c.startswith(alg + "/") and c.endswith("/" + name)]
                assert len(cols) == 12
                line.append(reduce(data.loc[group, cols].sum(axis=0)))
            vals.append(line)
    print("Fig7 limiting values", vals)
    for i, line in enumerate(vals):
        isA = i % 2 == 0
        assert min(line) >= 2 if isA else max(line) <= -1
        ax.axhspan(i - 0.5, i + 0.5, color="#e1f1fc" if isA else "#fceadd", lw=0)
        for j, v in enumerate(line):
            ax.text(
                j,
                i,
                str(v).replace("-", "−"),
                ha="center",
                va="center",
                fontsize=7.3,
                weight="bold",
            )
    ax.set(xlim=(-0.5, 7.5), ylim=(3.5, -0.5))
    ax.set_xticks(range(8), NAMES, fontsize=7.1)
    ax.set_yticks(range(4), ["CBAA  A min", "CBAA  B max", "ACBBA  A min", "ACBBA  B max"])
    ax.tick_params(length=0, pad=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axhline(1.5, lw=0.55, color=ink)
    save(f, "Fig7")


def paired():
    df = pd.read_csv("matched/processed/effects.csv")
    data = df[df.metric == "loss"].set_index(["arm", "rule", "layout"])
    f, (a, b) = plt.subplots(
        2, 1, figsize=(5.28, 4.15), layout="constrained", gridspec_kw={"height_ratios": [4, 7]}
    )

    def draw(ax, y, x, col, marker):
        ax.errorbar(
            x["mean"],
            y,
            xerr=np.array([[x["mean"] - x.lo], [x.hi - x["mean"]]]),
            color=col,
            fmt=marker,
            lw=1.05,
            ms=4,
            capsize=2,
            mec="white",
            mew=0.5,
        )

    for ax in (a, b):
        ax.axvline(0, c=ink, ls=":", lw=1)
        ax.grid(axis="x", color="#dfe6ea", lw=0.45)
    a.set_title("a   Ideal delivery across 192 scenarios", loc="left")
    rules = ["reserve", "arrival", "cbaa", "acbba"]
    for i, r in enumerate(rules):
        draw(a, i - 0.13, data.loc["ideal", r, "compact"], blue, "o")
        draw(a, i + 0.13, data.loc["ideal", r, "dispersed"], red, "s")
    a.set_yticks(range(4), ["Reservation", "Arrival priority", "CBAA", "ACBBA"])
    a.set_ylim(3.6, -0.6)
    a.set_xlim(-1.15, 7.65)
    a.set_xlabel("Synchronized minus even waiting loss (pp)")
    for lab, col, sym in [("Compact", blue, "o"), ("Dispersed", red, "s")]:
        a.plot([], [], sym, color=col, ms=4, label=lab)
    a.legend(
        loc="lower right",
        bbox_to_anchor=(1, 1.018),
        ncol=2,
        borderaxespad=0,
        handletextpad=0.2,
        columnspacing=0.65,
    )

    by = pd.read_csv("matched/processed/by_seed.csv")
    ix = np.random.default_rng(171002).integers(0, 96, size=(10000, 96))
    b.set_title("b   Dispersed starts on the same 96 scenarios", loc="left")
    for k, (r, col, marker) in enumerate(zip(rules, [blue, teal, red, purple], "os^D")):
        for i, arm in enumerate(
            ["ideal", "order", "separate", "slip", "fifo", "combined", "release"]
        ):
            g = by[
                (by.arm == arm)
                & (by.layout == "dispersed")
                & (by.rule == r)
                & (by.seed < 120096)
            ]
            v = g.pivot(index="seed", columns="schedule", values="loss")
            d = (v["sync"] - v["even"]).values
            lo, hi = np.quantile(d[ix].mean(1), [0.025, 0.975])
            draw(
                b,
                i + (k - 1.5) * 0.18,
                pd.Series(dict(mean=d.mean(), lo=lo, hi=hi)),
                col,
                marker,
            )
    b.set_ylim(6.63, -0.68)
    b.set_yticks(
        range(7),
        [
            "Ideal",
            "Receive order",
            "Cell exclusion",
            "Clock slip",
            "Slip + FIFO",
            "Combined",
            "Two releases",
        ],
    )
    b.set_xlabel("Synchronized minus even waiting loss (pp)")
    for lab, col, sym in zip(
        ["Reservation", "Arrival priority", "CBAA", "ACBBA"], [blue, teal, red, purple], "os^D"
    ):
        b.plot([], [], sym, color=col, ms=4, label=lab)
    b.legend(
        loc="upper center",
        bbox_to_anchor=(0.45, -0.23),
        ncol=4,
        borderaxespad=0,
        handletextpad=0.2,
        columnspacing=0.8,
    )
    save(f, "Fig8")


def launch():
    f, (a, b) = plt.subplots(
        1, 2, figsize=(5.28, 2.54), layout="constrained", gridspec_kw={"width_ratios": [1.2, 1]}
    )
    p = pd.read_csv("proximity/data/summary.csv")
    p = p[
        (p.metric == "loss")
        & (p.schedule == "gate")
        & (p.reference == "even")
        & (p.spread != "mixture")
    ].copy()
    p["width"] = p.spread.astype(float)
    p = p.sort_values("width")
    s = pd.read_csv("launch_stress/data/summary.csv")
    s = s[(s.metric == "loss") & (s.schedule == "gate")].set_index(["channel", "reference"])
    for ax in (a, b):
        ax.axhline(0, color=ink, ls=":", lw=1)
        ax.grid(axis="y", color="#dfe6ea", lw=0.45)
    a.set_title("a   Fixed start widths", loc="left")
    a.errorbar(
        p.width,
        p["mean"] * 100,
        yerr=[(p["mean"] - p.lower) * 100, (p.upper - p["mean"]) * 100],
        fmt="o",
        color=blue,
        ms=4,
        capsize=2,
        lw=1.05,
    )
    a.set_xticks(p.width, [".12", ".25", ".50", ".75", "1"])
    a.set_ylim(-1.38, 0.48)
    a.set_ylabel("Gate minus even waiting loss (pp)")
    a.set_xlabel("Relative width of starting square")
    b.set_title("b   Random start widths", loc="left")
    for k, ch in enumerate(["ideal", "fifo"]):
        x = s.loc[ch, "even"]
        b.errorbar(
            k,
            100 * x["mean"],
            yerr=[[100 * (x["mean"] - x.lower)], [100 * (x.upper - x["mean"])]],
            fmt=["o", "s"][k],
            color=[blue, red][k],
            ms=5,
            capsize=2,
            lw=1.05,
        )
        b.text(
            k,
            100 * x["mean"] + (0.3 if k else -0.31),
            f"{100 * x['mean']:+.2f}".replace("-", "−"),
            ha="center",
        )
    b.set(xlim=(-0.47, 1.47), ylim=(-0.76, 0.96))
    b.set_xticks([0, 1], ["Ideal", "FIFO"])
    b.set_xlabel("Channel")
    b.set_ylabel("Gate minus even waiting loss (pp)")
    save(f, "Fig9")


if __name__ == "__main__":
    certificate()
    paired()
    launch()

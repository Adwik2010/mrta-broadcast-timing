import numpy as np
import pandas as pd
from matplotlib import use

use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from src.model import simulate, scenario, Case
from .witness import trial
from .estimate import OUT

ink = "#163044"
blue = "#0072B2"
red = "#C54E00"
teal = "#008461"
purple = "#7E529E"
grey = "#61737E"
gold = "#A76D00"
palette = [blue, red, teal, purple, grey]
plt.rcParams.update(
    {
        "font.size": 8,
        "font.family": "DejaVu Sans",
        "axes.labelsize": 8,
        "axes.titlesize": 8.6,
        "axes.titleweight": "bold",
        "axes.titlepad": 6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8093A0",
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.titlecolor": ink,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "lines.linewidth": 1.45,
        "legend.frameon": False,
        "legend.fontsize": 7.2,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.grid": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    }
)
q = pd.read_csv(OUT / "paired.csv")
C = pd.read_csv(OUT / "cells.csv").set_index(["cell", "schedule"])
D = pd.read_csv(OUT / "follow.csv")


def fig(nr, nc, h, **kw):
    return plt.subplots(nr, nc, figsize=(5.28, h), layout="constrained", **kw)


def save(f, name):
    for ext in ["pdf", "png"]:
        f.savefig(f"figures/{name}.{ext}", dpi=500, metadata={"Creator": "Matplotlib"})
    plt.close(f)


def style(a, label, y=None, x=None):
    a.set_title(label, loc="left")
    if y:
        a.set_ylabel(y)
    if x:
        a.set_xlabel(x)
    a.set_axisbelow(True)
    a.grid(axis="y", color="#d8e1e6", lw=0.5)


def series(ax, x, z, c, m="o", label=None, k=100):
    a = z.to_numpy() if hasattr(z, "to_numpy") else np.asarray(z)
    mid, lo, hi = a.T * k
    ax.errorbar(
        x,
        mid,
        [mid - lo, hi - mid],
        lw=1.1,
        marker=m,
        ms=3.5,
        capsize=1.6,
        color=c,
        label=label,
    )


def phase(cell):
    return (
        q[(q.cell == cell) & (q.left == "sync") & (q.metric == "loss")][["mean", "low", "high"]]
        .iloc[0]
        .tolist()
    )


def intro():
    f, A = fig(2, 2, 3.65, gridspec_kw={"height_ratios": [1, 2]})
    for j, sch in enumerate(("sync", "even")):
        c = Case(seed=10000, schedule=sch, horizon=48, rotation=3)
        loc, tasks, *_ = scenario(c)
        row, path, goal, p, *_ = simulate(c, True)
        a = A[0, j]
        b = A[1, j]
        color = [red, blue][j]
        for i in range(10):
            a.scatter(p[:2, i] + [0, 8], [i + 1] * 2, color=color, marker="|", s=11, lw=1.55)
        a.axvline(7.5, color=grey, lw=0.8, ls=":")
        a.set(xticks=[0, 4, 8, 12, 15], yticks=[1, 5, 10], xlim=(-0.6, 15.6), ylim=(0.3, 10.7))
        style(
            a,
            ["a   Synchronized", "b   Even offsets"][j],
            "Robot ID" if j == 0 else None,
            "Send tick",
        )
        for i in range(10):
            b.plot(*path[:, i].T, lw=1.0, color=color, alpha=0.82)
        b.scatter(
            *tasks.T, s=17, marker="s", fc="white", ec=ink, lw=0.8, zorder=5, label="Task"
        )
        b.scatter(*loc.T, s=9, c=ink, zorder=6, label="Robot start")
        b.set(
            xlim=(-1, 39),
            ylim=(-1, 39),
            xticks=[0, 10, 20, 30],
            yticks=[0, 10, 20, 30],
            aspect="equal",
        )
        style(
            b,
            ["c   Paths under synchrony", "d   Paths with even offsets"][j],
            "Position y" if j == 0 else None,
            "Position x",
        )
    save(f, "Fig1")


def proof():
    f, axes = fig(2, 2, 3.62)
    for j, shared in enumerate([True, False]):
        for k, v in enumerate([(0, 0, 0), (0, 2, 4)]):
            a = axes[k, j]
            phases = (np.array(v) + (4 if shared else 0)) % 6
            path = trial(6, 13, shared, phases, True)
            t = trial(6, 13, shared, phases)
            assert max(t) <= 54
            who = ([1, 2, 0] if k == 0 else [2, 1, 0]) if shared else [0, 2, 1]
            for i in (0, 1, 2):
                c = [teal, red, blue][i]
                a.plot(
                    range(55),
                    path[:55, i],
                    color=c,
                    ls=["-", "--", ":"][i],
                    lw=[1.55, 1.55, 1.75][i],
                )
                a.text(
                    55.8,
                    path[54, i],
                    "ABC"[i],
                    color=c,
                    fontsize=7.6,
                    fontweight="bold",
                    va="center",
                )
            for time, i, target in zip(t, who, [0, 28, -28]):
                assert path[time, i] == target
                c = [teal, red, blue][i]
                a.scatter(time, target, ec=c, fc="white", s=13, lw=1.12, zorder=5)
                offset = (-6 if time >= 48 else 2, 6)
                if shared and time == 25:
                    offset = (-10, 6)
                if j == k == 1 and target == 0:
                    offset = (2, -10)
                a.annotate(
                    str(time),
                    (time, target),
                    xytext=offset,
                    textcoords="offset points",
                    color=ink,
                    fontsize=6.6,
                )
            a.set(
                xticks=[0, 12, 24, 36, 48],
                yticks=[-28, 0, 28],
                yticklabels=["Z  −28", "X     0", "Y   28"],
                ylim=(-36, 46),
                xlim=(-1, 60),
            )
            style(
                a,
                [
                    "a   Shared, synchronized",
                    "b   Separate, synchronized",
                    "c   Shared, even offsets",
                    "d   Separate, even offsets",
                ][2 * k + j],
                "Position" if j == 0 else None,
                "Elapsed ticks" if k == 1 else None,
            )
    save(f, "Fig2")


def main():
    f, A = fig(2, 2, 4.35)
    for i, (lay, title) in enumerate(
        [("depot", "a   Central depot"), ("uniform", "b   Dispersed starts")]
    ):
        a = A[0, i]
        for j, (pol, name) in enumerate(
            [
                ("auction", "Anchor"),
                ("eta", "Arrival time"),
                ("moving", "Refreshed"),
                ("reserve", "Reservation"),
                ("greedy", "Greedy"),
            ]
        ):
            series(
                a,
                np.arange(4) + 0.037 * (j - 2),
                [phase(f"2_{lay}{n}_{pol}") for n in (5, 10, 20, 50)],
                palette[j],
                "o^sDX"[j],
                name,
            )
        a.set_xticks(range(4), [5, 10, 20, 50])
        a.axhline(0, color=ink, lw=0.55)
        style(a, title, "Loss difference (pp)" if i == 0 else None, "Team size")
    r = pd.read_csv(OUT / "rotations.csv")
    for j, (layout, label) in enumerate(
        [("depot", "c   Anchored bids at depot"), ("uniform", "d   Dispersed, anchored bids")]
    ):
        a = A[1, j]
        for sch, c, m, l in [("sync", red, "s", "Sync"), ("even", blue, "o", "Even")]:
            sub = r[(r.cell == f"1_{layout}_auction") & (r.schedule == sch)]
            a.plot(sub.rotation, 100 * sub.loss, color=c, marker=m, ms=3, label=l)
        a.set_xticks(range(8))
        style(a, label, "Mean loss (%)" if j == 0 else None, "Common rotation (ticks)")
        if j == 0:
            a.legend(loc="center right")
    h, l = A[0, 0].get_legend_handles_labels()
    handles = [
        Line2D([0], [0], color=g[0].get_color(), marker=g[0].get_marker(), ms=4) for g in h
    ]
    f.legend(
        handles,
        l,
        loc="outside upper center",
        ncol=5,
        columnspacing=1.0,
        handlelength=1.35,
        handletextpad=0.38,
    )
    save(f, "Fig3")


def reversal():
    f, A = fig(1, 2, 2.45)
    for i, (name, label, k) in enumerate(
        [("loss", "a   Waiting loss", 100), ("distance", "b   Travel distance", 1)]
    ):
        a = A[i]
        for tag, col, m, lab in [
            ("anchor", blue, "o", "Last service"),
            ("current", red, "^", "Current"),
        ]:
            s = D[(D.metric == name) & (D.choice == tag)]
            series(a, s.spread * 100, s[["diff", "low", "high"]], col, m, lab, k)
        a.set_xticks([12, 25, 50, 75, 100])
        a.axhline(0, color=ink, lw=0.6)
        style(
            a, label, ["Sync − even (pp)", "Sync − even (units)"][i], "Start square width (%)"
        )
        if i == 0:
            a.legend(loc="upper right", handlelength=1.4)
    save(f, "Fig4")


def network():
    f, A = fig(2, 2, 4.3)
    for j, rho in enumerate([0, 8]):
        a = A[0, j]
        for ch, col, m, label in [
            ("ideal", blue, "o", "Unqueued"),
            ("fifo", teal, "s", "FIFO"),
            ("buffer", red, "^", "Finite"),
        ]:
            series(
                a,
                [0, 10, 25, 50],
                [phase(f"3_depot_{ch}_{p}_{rho if p else 0}_auction") for p in (0, 10, 25, 50)],
                col,
                m,
                label,
            )
        a.set(xticks=[0, 10, 25, 50], ylim=(5, 14))
        style(
            a,
            ["a   Independent loss", "b   Persistent loss"][j],
            "Loss difference (pp)" if j == 0 else None,
            "Erasure probability (%)",
        )
        if j:
            a.legend(
                loc="lower left",
                ncol=1,
                handlelength=1,
                fontsize=6.5,
                borderaxespad=0.15,
                labelspacing=0.1,
            )
    a = A[1, 0]
    z = np.array(
        [
            [phase(f"5_density_depot{d}_{p}")[0] * 100 for d in (1, 2, 4)]
            for p in ("auction", "moving", "eta")
        ]
    )
    a.imshow(z, vmin=0, vmax=15, cmap="Blues", aspect="auto")
    for i, j in np.ndindex(z.shape):
        a.text(
            j,
            i,
            f"{z[i, j]:.1f}",
            ha="center",
            va="center",
            color="white" if z[i, j] > 8 else ink,
        )
    a.set(
        xticks=range(3),
        xticklabels=[1, 2, 4],
        yticks=range(3),
        yticklabels=["Anchor", "Refreshed", "Arrival"],
    )
    a.set_title("c   Depot loss gap (pp)", loc="left")
    a.set_xlabel("Tasks per robot")
    a = A[1, 1]
    for sch, m, c, label in [("sync", "s", red, "Sync"), ("even", "o", blue, "Even")]:
        n = [5, 10, 20, 50]
        a.plot(
            range(4),
            [C.loc[(f"2_depot{i}_auction", sch), "median_kernel_ms"] for i in n],
            color=c,
            marker=m,
            ms=3,
            label=label,
        )
    a.set_xticks(range(4), n)
    a.set_yscale("log")
    a.legend()
    style(a, "d   Kernel runtime", "Milliseconds", "Team size")
    save(f, "Fig5")


def scheduling():
    f, (a, b) = fig(1, 2, 2.72, gridspec_kw={"width_ratios": [1, 1.16]})
    cell = "4_buffer10_auction"
    tags = ["even", "load", "adaptive", "conflict", "random", "jitter", "redraw", "sync"]
    labels = [
        "Even",
        "Load only",
        "Adaptive",
        "Rivals only",
        "Random",
        "Jitter",
        "Redraw",
        "Sync",
    ]
    for y, (s, label) in enumerate(zip(tags, labels)):
        v = C.loc[cell, s]
        col = blue if s == "even" else red if s == "adaptive" else grey
        a.plot([v.low * 100, v.high * 100], [y, y], lw=1.6, color=col)
        a.plot([v.loss * 100], [y], "o", ms=3.5, color=col)
    a.set_yticks(np.arange(8), labels)
    a.invert_yaxis()
    style(a, "a   Scheduling rules", None, "Mean waiting loss (%)")
    styles = [
        ("ideal", "o", blue, "Unqueued"),
        ("fifo", "s", teal, "FIFO"),
        ("buffer", "^", red, "Finite"),
    ]
    for ch, m, col, label in styles:
        for s, fill in [("sync", "white"), ("even", col)]:
            vals = C.loc[[(f"3_depot_{ch}_{p}_0_auction", s) for p in (0, 10, 25, 50)]]
            b.plot(
                vals.pdr * 100,
                vals.completion * 100,
                c=col,
                ls="-" if s == "even" else "--",
                marker=m,
                ms=4,
                mfc=fill,
                lw=1.1,
                label=label if s == "even" else None,
            )
    b.set_ylim(54, 100)
    style(b, "b   Service and delivery", "Tasks complete (%)", "Copies received (%)")
    b.legend(loc="lower right", fontsize=6.8)
    save(f, "Fig6")


if __name__ == "__main__":
    intro()
    proof()
    main()
    reversal()
    network()
    scheduling()

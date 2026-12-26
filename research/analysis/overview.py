from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd

INK = "#162f42"
MUTED = "#536a79"


def plot(axis, data, measure, color, scale, limits, ticks, title, fmt):
    rows = data.loc[data.metric == measure].sort_values("spread")
    xs = rows.spread.to_numpy() * 100
    ys = rows["diff"].to_numpy() * scale
    lower = ys - rows.low.to_numpy() * scale
    upper = rows.high.to_numpy() * scale - ys
    axis.set(ylim=limits, xlim=(2, 110), xticks=xs, yticks=ticks)
    axis.set_xticklabels([f"{x:.0f}%" for x in xs])
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0, pad=6, colors=MUTED, labelsize=10)
    axis.grid(axis="y", color="#d8e3ea", linewidth=0.8)
    axis.axhline(0, color="#607580", linewidth=1.1)
    axis.set_title(title, loc="left", color=INK, weight="bold", size=12, pad=10)
    axis.errorbar(
        xs,
        ys,
        yerr=[lower, upper],
        color=color,
        marker="o",
        markersize=5.2,
        linewidth=2.1,
        capsize=3,
        zorder=3,
    )
    for i, offset in ((0, 14 if measure == "loss" else -24), (-1, 15)):
        axis.annotate(
            format(ys[i], fmt).replace("-", "−"),
            (xs[i], ys[i]),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            size=11.5,
            color=color,
            weight="bold",
        )


def main():
    df = pd.read_csv(Path("results/processed/follow.csv"))
    df = df[df.choice == "anchor"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.25, top=0.72, wspace=0.21)
    fig.text(
        0.025,
        0.91,
        "What changes when broadcasts are staggered?",
        size=18,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.025,
        0.84,
        "20 robots, 40 tasks and 240 paired scenarios with ideal delivery. Positive values favor staggering.",
        size=11,
        color=MUTED,
    )
    plot(
        axes[0],
        df,
        "loss",
        "#076598",
        100,
        (-2.7, 14),
        [0, 5, 10],
        "Waiting saved (percentage points)",
        "+.2f",
    )
    plot(
        axes[1],
        df,
        "distance",
        "#05775f",
        1,
        (-8, 212),
        [0, 50, 100, 150, 200],
        "Team travel saved (distance units)",
        ".1f",
    )
    fig.text(
        0.52,
        0.122,
        "Width of the starting region as a fraction of the map width",
        ha="center",
        weight="bold",
        size=10.5,
        color=INK,
    )
    fig.text(
        0.52,
        0.047,
        "Earliest-commitment reservations. Whiskers show pointwise 95% paired bootstrap intervals.",
        ha="center",
        size=10,
        color=MUTED,
    )
    fig.savefig("timing.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

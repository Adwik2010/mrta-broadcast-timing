from pathlib import Path
import re
import pandas as pd
from analysis.estimate import OUT


def rows():
    c = pd.read_csv(OUT / "cells.csv").set_index(["cell", "schedule"])
    q = pd.read_csv(OUT / "paired.csv").set_index(["cell", "left", "right", "metric"])
    f = pd.read_csv(OUT / "follow.csv")
    slots = pd.read_csv(OUT / "phase_changes.csv").set_index(["cell", "schedule"])
    out = {}
    rows = []
    for var, k, name in [
        ("loss", 100, "Waiting loss (\\%)"),
        ("completion", 100, "Tasks complete (\\%)"),
        ("success", 100, "Missions complete (\\%)"),
        ("restricted_time", 1, "Capped makespan"),
        ("duplicate_time", 1, "Excess robot-ticks"),
        ("distance", 1, "Team travel"),
        ("changes", 1, "Immediate switches"),
        ("loser_ticks", 1, "Initial loser-ticks"),
    ]:
        a = "1_depot_auction"
        s, e = (k * c.loc[(a, j), var] for j in ("sync", "even"))
        v = q.loc[(a, "sync", "even", var)]
        rows.append(
            f"{name} & {s:.2f} & {e:.2f} & "
            + f"\u0024{v['mean'] * k:.2f}\u0024 & \u0024[{v.low * k:.2f},{v.high * k:.2f}]\u0024"
        )
    out["primary"] = rows
    rows = []
    h = pd.read_csv(OUT / "hypotheses.csv")
    for _, v in h.iterrows():
        rows.append(
            f"{v.test} & {v.n} & {v['mean'] * 100:.2f} & \u0024[{v.low * 100:.2f},{v.high * 100:.2f}]\u0024 & {v.dz:.2f} & {v.t:.2f} & {v.positive}/{v.negative}/{v.ties}"
        )
    out["tests"] = rows
    rows = []
    for tag, nm in [
        ("loss", "Loss (\\%)"),
        ("completion", "Complete (\\%)"),
        ("distance", "Travel"),
        ("duplicate_time", "Excess time"),
        ("repeat", "Diversions"),
    ]:
        for x in [0.12, 1.0]:
            v = f[(f.choice == "anchor") & (f.spread == x) & (f.metric == tag)].iloc[0]
            k = 100 if tag in ["loss", "completion"] else 1
            rows.append(
                ("Depot" if x == 0.12 else "Full")
                + f" & {nm} & {v['sync'] * k:.2f} & {v['even'] * k:.2f} & \u0024{v['diff'] * k:.2f}\u0024 & \u0024[{v.low * k:.2f},{v.high * k:.2f}]\u0024"
            )
    out["replication"] = rows
    rows = []
    for p, lab in [
        ("sync", "Synchronized"),
        ("random", "Fixed random"),
        ("jitter", "Jitter"),
        ("redraw", "Redraw"),
        ("load", "Load only"),
        ("conflict", "Rivals only"),
        ("adaptive", "Adaptive"),
        ("even", "Even"),
    ]:
        v = c.loc[("4_buffer10_auction", p)]
        changes = slots.loc[("4_buffer10_auction", p), "phase_changes"]
        rows.append(
            f"{lab} & {100 * v.loss:.2f} & {100 * v.completion:.2f} & {v.delivered:.1f} & {v.age:.2f} & {changes:.2f}"
        )
    out["adapt"] = rows
    import json

    census = json.loads(Path("census/summary.json").read_text())["ordered"]
    out["census"] = []
    for algorithm in ("CBAA", "ACBBA"):
        line = census[algorithm]
        out["census"].append(
            " & ".join(
                [algorithm] + [f"{line[k]:,}" for k in ("help", "tie", "hurt", "both_maps")]
            )
        )
    from couplings.check import C, D, load

    starts, _ = load([*C, *D])
    items = [
        name + " & " + "".join(str(k) for xy in starts[i] for k in xy) + " & " + str(w)
        for name, group in [("C", C), ("D", D)]
        for i, w in group.items()
    ]
    out["coupling"] = [" & ".join(items[i::4]) for i in range(4)]
    r = pd.read_csv("location_retrain/data/summary.csv")
    out["later"] = []
    for v, tag in zip(
        pd.read_csv("later/processed/tests.csv").itertuples(),
        ("Periodic", "Common opening", "Change"),
        strict=True,
    ):
        out["later"].append(
            f"{tag} & ${v.mean_pp:.2f}$ & $[{v.low:.2f},{v.high:.2f}]$ & ${v.dz:.2f}$ & {v.positive} & {v.tie} & {v.negative}"
        )
    out["refit"] = []
    for v in pd.read_csv("location_retrain/data/selection.csv").itertuples():
        cells = r[
            (r.placement == v.placement)
            & (r.channel == v.channel)
            & (r.schedule == "gate")
            & (r.reference == "refit")
        ].set_index("metric")
        fields = [
            v.placement.title(),
            ("FIFO" if v.channel == "fifo" else "Ideal"),
            f"{v.q:.1f}",
        ]
        for k, d, scale in [("loss", 3, 100), ("distance", 1, 1)]:
            values = [f"{scale * cells.loc[k, j]:.{d}f}" for j in ["mean", "lower", "upper"]]
            fields.append("$" + values[0] + "\\ [" + values[1] + ", " + values[2] + "]$")
        out["refit"].append(" & ".join(fields))
    return {t: "\n".join(line + r" \\" for line in lines) for t, lines in out.items()}


if __name__ == "__main__":
    p = Path("manuscript/paper.tex")
    s = p.read_text(encoding="utf8")
    for name, x in rows().items():
        pattern = f"% BEGIN {name}\n.*?% END {name}"
        s, k = re.subn(pattern, lambda _: f"% BEGIN {name}\n{x}\n% END {name}", s, flags=re.S)
        assert k == 1
    p.write_text(s, encoding="utf8")

import json
from pathlib import Path
from dataclasses import asdict
from src.model import Case


def design():
    rows = []

    def add(stage, tag, reps, policies=("auction",), schedules=("sync", "even"), **kw):
        for p in policies:
            d = asdict(Case(policy=p, **({"horizon": 48} | kw)))
            for k in ("seed", "schedule", "rotation"):
                d.pop(k)
            rows.append(
                dict(
                    stage=stage,
                    cell=f"{stage}_{tag}_{p}",
                    start=10000 * stage,
                    reps=reps,
                    schedules=list(schedules),
                    case=d,
                )
            )

    for layout in ("depot", "uniform"):
        add(1, layout, 320, ("auction", "moving", "eta"), layout=layout)
        for n in (5, 10, 20, 50):
            add(
                2,
                f"{layout}{n}",
                80,
                ("auction", "reserve", "greedy", "moving", "eta"),
                n=n,
                layout=layout,
            )
        for link in ("ideal", "fifo", "buffer"):
            for loss, rho in [
                (0.0, 0.0),
                (0.1, 0.0),
                (0.25, 0.0),
                (0.5, 0.0),
                (0.1, 0.8),
                (0.25, 0.8),
                (0.5, 0.8),
            ]:
                add(
                    3,
                    f"{layout}_{link}_{int(100 * loss)}_{int(10 * rho)}",
                    64,
                    ("auction", "direct"),
                    layout=layout,
                    channel=link,
                    loss_p=loss,
                    rho=rho,
                )
    for link in ("ideal", "fifo", "buffer"):
        for n in (10, 20):
            add(
                4,
                f"{link}{n}",
                112,
                schedules=(
                    "sync",
                    "even",
                    "random",
                    "jitter",
                    "redraw",
                    "adaptive",
                    "load",
                    "conflict",
                ),
                channel=link,
                n=n,
                loss_p=0.1 if link != "ideal" else 0.0,
            )
    for layout in ("depot", "uniform"):
        for d in (1, 2, 4):
            add(
                5,
                f"density_{layout}{d}",
                96,
                ("auction", "moving", "eta"),
                density=d,
                layout=layout,
            )
        for gate in ("sample", "release", "both"):
            add(5, f"gate_{layout}_{gate}", 96, gate=gate, layout=layout)
        for P in (4, 8, 12, 16):
            add(5, f"clock_{layout}_{P}", 96, period=P, layout=layout)
        for tag, kw in [
            ("slow", dict(reaction=3)),
            ("hetero", dict(speed_var=0.25)),
            ("range", dict(radius=12.0)),
            ("long", dict(horizon=96)),
        ]:
            add(5, f"{tag}_{layout}", 96, layout=layout, **kw)
    for layout in ("depot", "shared", "edge", "uniform", "cluster"):
        add(
            5,
            "bid_" + layout,
            96,
            ("auction", "moving", "eta", "rebid", "blind"),
            layout=layout,
        )
    return rows


if __name__ == "__main__":
    rows = design()
    assert len({row["cell"] for row in rows}) == len(rows)
    Path("configs/main.json").write_text(json.dumps(rows, indent=2) + "\n")
    for s in range(1, 6):
        print(
            s,
            sum(
                c["reps"] * len(c["schedules"]) * c["case"]["period"]
                for c in rows
                if c["stage"] == s
            ),
        )

import csv, gzip, io, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matched import model
from later.run import calendar


def run(out):
    out.mkdir(exist_ok=False, parents=True)
    original = model.Agent.read
    design = {
        "full": (True, True),
        "completions": (True, False),
        "claims": (False, True),
        "neither": (False, False),
    }

    def masked(a, arrivals):
        original(
            a,
            [
                (i, t, seen if done or t == 0 else set(), bids if claims or t == 0 else [])
                for i, t, seen, bids in arrivals
            ],
        )

    buf = io.StringIO()
    writer = None
    totals = []
    with open("later/processed/by_seed.csv") as f:
        scenarios = list(csv.DictReader(f))
    for row in scenarios:
        key = int(row["seed"])
        world = model.scenario(key)
        with gzip.open(f"later/data/{key}.csv.gz", "rt") as src:
            baseline = {
                (s["schedule"], int(s["rotation"])): s
                for s in csv.DictReader(src)
                if s["timing"] == "opening"
            }
        deltas = []
        for name, (done, claims) in design.items():
            area = 0
            with (
                patch.object(model, "times", calendar),
                patch.object(model.Agent, "read", masked),
            ):
                for mode in ("sync", "even"):
                    for j in range(6):
                        obs = model.trial(world, "dispersed", "reserve", "ideal", mode, j)
                        assert obs["tx"] == 24 and obs["rx"] == 120 and obs["exposure"] == 310
                        if name == "full":
                            assert all(int(baseline[mode, j][k]) == v for k, v in obs.items())
                        area += obs["area"] * (1 if mode == "sync" else -1)
                        detail = dict(seed=key, filter=name, schedule=mode, rotation=j, **obs)
                        if writer is None:
                            writer = csv.DictWriter(buf, fieldnames=detail, lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(detail)
            deltas.append(area)
        assert deltas[0] == int(row["opening"]) and deltas[-1] == 0
        totals.append(deltas)
    assert len(totals) == 320 and len(buf.getvalue().splitlines()) == 15361
    (out / "records.csv.gz").write_bytes(
        gzip.compress(buf.getvalue().encode(), mtime=0, compresslevel=6)
    )
    x = np.array(totals) / 18.6
    keys = [*design, "full_minus_completions", "full_minus_claims"]
    idx = np.random.default_rng(2789).integers(320, size=(10000, 320))
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["contrast", "mean_pp", "low", "high", "positive", "zero", "negative"])
        for name, a in zip(
            keys, np.column_stack([x, x[:, 0] - x[:, 1], x[:, 0] - x[:, 2]]).T, strict=True
        ):
            w.writerow(
                [
                    name,
                    a.mean(),
                    *np.quantile(a[idx].mean(1), [0.025, 0.975]),
                    sum(a > 0),
                    sum(a == 0),
                    sum(a < 0),
                ]
            )
    print((out / "summary.csv").read_text())


if __name__ == "__main__":
    run(Path(sys.argv[1]))

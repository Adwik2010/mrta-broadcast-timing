import numpy as np
import pandas as pd
from analysis.estimate import OUT


def estimate():
    x = pd.read_csv("results/raw/follow.csv.gz")
    x = x[(x.choice == "anchor") & x.spread.isin([0.12, 1])].copy()
    x["horizon"] = 48
    x = pd.concat([x, pd.read_csv("results/raw/horizon.csv.gz")], ignore_index=True)
    x["waiting"] = x.horizon * x.loss
    keys = ["seed", "horizon", "spread", "schedule", "rotation"]
    assert not x.duplicated(keys).any() and len(x) == 240 * 3 * 2 * 2 * 8
    for k, vals in zip(
        keys, [range(60000, 60240), [48, 96, 256], [0.12, 1], ["sync", "even"], range(8)]
    ):
        assert set(x[k]) == set(vals)
    assert x.offered.eq(20 * x.horizon // 8).all()
    x["done"] = x.completion.eq(1).astype(int)
    B = np.random.default_rng(9635).multinomial(240, [1 / 240] * 240, size=10000) / 240
    rows = []
    for (H, f), z in x.groupby(["horizon", "spread"]):
        s = z.groupby(["seed", "schedule"])[
            ["waiting", "completion", "distance", "done"]
        ].mean()
        a = s.xs("sync", level="schedule")
        b = s.xs("even", level="schedule")
        diff = a - b
        for metric in s.columns:
            v = diff[metric].to_numpy()
            lo, hi = np.quantile(B @ v, [0.025, 0.975])
            rows.append([H, f, metric, a[metric].mean(), b[metric].mean(), v.mean(), lo, hi])
        if (H, f) == (48, 1.0):
            ticks = -40 * diff.waiting.to_numpy()
            units = diff.distance.to_numpy()
            den = B @ units
            assert (den > 0).all() and ticks.mean() > 0
            lo, hi = np.quantile((B @ ticks) / den, [0.025, 0.975])
            result = dict(
                added_total_wait=ticks.mean(),
                travel_saved=units.mean(),
                break_even=ticks.mean() / units.mean(),
                low=lo,
                high=hi,
                min_den=den.min(),
            )
            pd.DataFrame([result]).to_csv(OUT / "tradeoff.csv", index=False)
            print(result)
    df = pd.DataFrame(
        rows, columns=["H", "spread", "metric", "sync", "even", "gap", "low", "high"]
    )
    df.to_csv(OUT / "horizon.csv", index=False)
    print(df.to_string(index=False))
    print(
        "Incomplete runs across both schedules and starts",
        x.groupby("horizon").done.apply(lambda t: (t == 0).sum()),
    )


if __name__ == "__main__":
    estimate()

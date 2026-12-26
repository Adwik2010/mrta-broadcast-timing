from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
from analysis.estimate import OUT, holm


def estimate():
    d = pd.read_csv("results/raw/follow.csv.gz")
    keys = ["seed", "choice", "spread", "schedule", "rotation"]
    assert not d.duplicated(keys).any() and len(d) == 38400 and d.offered.eq(120).all()
    for k, space in zip(
        keys,
        [
            range(60000, 60240),
            ["anchor", "current"],
            [0.12, 0.25, 0.5, 0.75, 1],
            ["even", "sync"],
            range(8),
        ],
    ):
        assert set(d[k]) == set(space)
    per = d.groupby(keys[:-1])[list(d.columns[5:])].mean()
    weights = np.random.default_rng(9635).multinomial(240, [1 / 240] * 240, size=10000) / 240
    rows = []
    family = []
    for (rule, side), g in per.groupby(level=["choice", "spread"]):
        left = g.xs("sync", level="schedule")
        right = g.xs("even", level="schedule")
        diff = left - right
        for var, x in diff.items():
            v = x.to_numpy()
            lo, hi = np.quantile(weights @ v, [0.025, 0.975])
            row = dict(
                choice=rule,
                spread=side,
                metric=var,
                sync=left[var].mean(),
                even=right[var].mean(),
                diff=v.mean(),
                low=lo,
                high=hi,
                pos=sum(v > 1.0e-12),
                neg=sum(v < -1.0e-12),
                ties=sum(abs(v) <= 1.0e-12),
            )
            if var == "loss" and rule == "anchor" and side in (0.12, 1):
                row["t"], row["p"] = ttest_1samp(v, 0.0)
                family.append(row)
            rows.append(row)
    for row, p in zip(family, holm([r["p"] for r in family])):
        row["holm"] = p
    ans = pd.DataFrame(rows)
    ans.to_csv(OUT / "follow.csv", index=False)
    print(
        ans.loc[
            (ans.metric == "loss") | ((ans.choice == "anchor") & (ans.spread.isin([0.12, 1]))),
            :,
        ].to_string(index=False)
    )


if __name__ == "__main__":
    estimate()

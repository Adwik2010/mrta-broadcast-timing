import numpy as np
import pandas as pd
from analysis.estimate import OUT


def run():
    d = pd.read_csv("results/raw/diagnostic.csv.gz")
    keys = ["seed", "layout", "schedule", "rotation", "rule"]
    assert len(d) == 15360 and not d.duplicated(keys).any() and d.offered.eq(120).all()
    w = np.random.default_rng(465).multinomial(160, [1 / 160] * 160, size=10000) / 160
    rows = []
    for layout, dd in d.groupby("layout"):
        vals = dd.groupby(["rule", "schedule", "seed"])[list(d.columns[5:])].mean()
        for m in ["loss", "completion", "distance", "duplicate_time", "fast", "idle"]:
            base = vals.loc["original"][m].unstack(level="schedule")
            for rule in ["original", "faster", "wait"]:
                z = vals.loc[rule][m].unstack(level="schedule")
                q = z - base

                def stat(name, u):
                    lo, hi = np.quantile(w @ u.to_numpy(), [0.025, 0.975])
                    rows.append(
                        dict(
                            layout=layout,
                            rule=rule,
                            metric=m,
                            contrast=name,
                            mean=u.mean(),
                            low=lo,
                            high=hi,
                        )
                    )

                for tag in ("sync", "even"):
                    stat(tag, z[tag])
                    stat(tag + "_minus_original", q[tag])
                stat("gap", z["sync"] - z["even"])
                stat("change_in_gap", q["sync"] - q["even"])
    ans = pd.DataFrame(rows)
    ans.to_csv(OUT / "diagnostic.csv", index=False)
    print(
        ans[
            ans.metric.eq("loss")
            & ans.contrast.isin(
                ["gap", "change_in_gap", "even_minus_original", "sync_minus_original"]
            )
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()

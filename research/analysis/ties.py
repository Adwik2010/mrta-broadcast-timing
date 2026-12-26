from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from analysis.estimate import OUT
from experiments.ties import RULES, names


def estimate():
    for k, v in json.loads(Path("configs/ties_hash.json").read_text()).items():
        assert hashlib.sha256(Path(k).read_bytes()).hexdigest() == v
    raw = pd.read_csv("results/raw/ties.csv.gz")
    key = ["seed", "layout", "rule", "schedule", "rotation"]
    for k, values in zip(
        key, [range(80000, 80240), ["depot", "uniform"], RULES, ["sync", "even"], range(8)]
    ):
        assert set(raw[k]) == set(values)
    assert len(raw) == 23040 and not raw.duplicated(key).any()
    assert raw.offered.eq(120).all() and not raw.isna().any().any()
    data = raw.groupby(key[:-1])[names].mean()
    B = np.random.default_rng(8117).multinomial(240, [1 / 240] * 240, size=10000) / 240
    summary = []
    for layout in ["depot", "uniform"]:
        sub = data.xs(layout, level="layout")
        sync = sub.xs("sync", level="schedule")
        even = sub.xs("even", level="schedule")
        gap = sync - even
        base = gap.xs("id", level="rule")
        for rule in RULES:
            values = gap.xs(rule, level="rule")
            joint = int(((values.distance > 1e-12) & (values.loss < -1e-12)).sum())
            for name in names:
                x = values[name].to_numpy()
                change = x - base[name].to_numpy()
                low, high = np.quantile(B @ x, [0.025, 0.975])
                dl, dh = np.quantile(B @ change, [0.025, 0.975])
                summary.append(
                    dict(
                        layout=layout,
                        rule=rule,
                        metric=name,
                        sync=sync.xs(rule, level="rule")[name].mean(),
                        even=even.xs(rule, level="rule")[name].mean(),
                        gap=x.mean(),
                        low=low,
                        high=high,
                        change=change.mean(),
                        change_low=dl,
                        change_high=dh,
                        joint_count=joint,
                    )
                )
    ans = pd.DataFrame(summary)
    ans.to_csv(OUT / "ties.csv", index=False)
    print(ans.loc[ans.metric.isin(["loss", "distance", "completion"])].to_string(index=False))


if __name__ == "__main__":
    estimate()

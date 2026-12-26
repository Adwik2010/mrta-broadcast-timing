from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main(path):
    x = pd.read_csv(ROOT / "launch_stress/data/runs.csv.gz")
    assert len(x) == 18432 and set(x.seed) == set(range(140000, 140192))
    assert x.offered.eq(120).all() and x.offered_bytes.eq(122880).all()
    assert not x.duplicated(["seed", "channel", "schedule", "rotation"]).any()
    assert set(x.rotation) == set(range(8))
    assert x.groupby(["seed", "channel", "schedule"]).size().eq(8).all()
    x["area"] = (x.loss * 1920).round().astype(int)
    assert np.abs(x.area / 1920 - x.loss).max() < 1e-12
    y = (
        x.groupby(["seed", "channel", "schedule"])[["area", "distance", "late"]]
        .mean()
        .unstack([1, 2])
    )

    def d(metric, c):
        return (y[metric, c, "gate"] - y[metric, c, "even"]).to_numpy()

    save = -d("area", "ideal")
    extra = d("distance", "ideal")
    diff = (d("area", "fifo") + save) / 19.2
    pending = d("late", "fifo")
    idx = np.random.default_rng(140192).integers(0, len(y), size=(10000, len(y)))

    def means(q):
        return np.r_[q.mean(), q[idx].mean(1)]

    assert np.all(means(extra) > 0)
    out = []
    for key, a in [
        ("waiting_saved_task_ticks", means(save)),
        ("extra_team_distance", means(extra)),
        ("break_even", means(save) / means(extra)),
        ("fifo_minus_ideal_pp", means(diff)),
        ("extra_fifo_pending", means(pending)),
    ]:
        out.append([key, a[0], *np.quantile(a[1:], [0.025, 0.975])])
    result = pd.DataFrame(out, columns=["statistic", "estimate", "low", "high"])
    result.to_csv(path, index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("output", type=Path)
    main(p.parse_args().output)

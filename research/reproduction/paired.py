import csv, gzip, itertools
import numpy as np
from scipy.stats import t as student
from pathlib import Path


def read(path):
    with gzip.open(path, "rt", newline="") as f:
        for row in csv.DictReader(f):
            row.pop("cpu_ms", None)
            yield row


def sample(path, start, n, m):
    seen = 0
    table = {}
    for row, archive in zip(
        read(Path("replay") / path), read(Path("results/raw") / path), strict=True
    ):
        assert row == archive
        seed, r = int(row["seed"]) - start, int(row["rotation"])
        sch = {"sync": 0, "even": 1}[row["schedule"]]
        tag = (row.get("choice", "auction"), float(row.get("spread", ".12")))
        t = table.setdefault(tag, np.full((n, 8, 2, 5), np.nan))
        assert 0 <= r < 8 and 0 <= seed < n and np.isnan(t[seed, r, sch, 0])
        loss = float(row["loss"]) * m * 48
        assert abs(round(loss) - loss) < 1e-9
        t[seed, r, sch] = [
            round(loss),
            float(row["distance"]),
            float(row["duplicate_time"]),
            float(row["completion"]),
            float(row.get("repeat", 0)),
        ]
        seen += 1
    print("Matched all scientific CSV fields in", path, seen)
    for t in table.values():
        assert np.isfinite(t).all()
    return table


def estimate(t, seed, m):
    n = len(t)
    w = np.random.default_rng(seed).multinomial(n, [1 / n] * n, size=10000)
    diff = t[:, :, 0] - t[:, :, 1]
    loss = diff[:, :, 0]
    scale = 100 / (48 * m)
    paired = loss.sum(axis=1)
    avg = paired * scale / 8
    print("schedule loss", t[:, :, :, 0].mean(axis=(0, 1)) * scale)
    print(
        "loss diff + 95% CI (pp)",
        avg.mean(),
        np.percentile(w @ paired * scale / (8 * n), [2.5, 97.5]),
    )
    print(
        "relative penalty",
        100 * loss.mean() / t[:, :, 1, 0].mean(),
        np.percentile(100 * (w @ paired) / (w @ t[:, :, 1, 0].sum(axis=1)), [2.5, 97.5]),
    )
    z = np.sqrt(n) * avg.mean() / avg.std(ddof=1)
    loo = (avg.sum() - avg) / (n - 1)
    print("t, p, loo", z, 2 * student.sf(abs(z), n - 1), loo.min(), loo.max())
    print("signs +,-,0", sum(avg > 0), sum(avg < 0), sum(avg == 0))
    print("by rotation pp", scale * loss.mean(axis=0))
    d = diff.mean(axis=1)
    print("travel, excess time, completion fraction, diversions", d[:, 1:].mean(axis=0))
    travel = d[:, 1]
    print(
        "shorter travel count, joint, lower excess count",
        sum(travel > 1e-12),
        sum((paired < 0) & (travel > 1e-12)),
        sum(d[:, 2] > 0),
    )
    print("travel interval", np.percentile(w @ travel / n, [2.5, 97.5]))


main = sample("main/1_depot_auction.csv.gz", 10000, 320, 20)
estimate(main["auction", 0.12], 2727, 20)
held = sample("follow.csv.gz", 60000, 240, 40)
for tag in ("anchor", 0.12), ("anchor", 1.0), ("current", 0.12), ("current", 1.0):
    print(tag)
    estimate(held[tag], 9635, 40)

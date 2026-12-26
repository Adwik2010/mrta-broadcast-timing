import csv, hashlib, gzip, sys
from pathlib import Path
from itertools import product
import numpy as np
from scipy.stats import ttest_1samp


def analyze(src, dest):
    for row in (src / "outcomes.sha256").read_text().splitlines():
        h, k = row.split("  ")
        assert hashlib.sha256((src / k).read_bytes()).hexdigest() == h
    keys = [
        int(r["seed"])
        for r in csv.DictReader((src / "screen.csv").open())
        if int(r["included"])
    ]
    assert len(keys) == len(set(keys)) == 320
    ix = ["periodic", "opening", "opening_minus_periodic"]
    data = []
    for seed in keys:
        with gzip.open(src / f"{seed}.csv.gz", "rt") as f:
            rows = list(csv.DictReader(f))
        a = {(r["timing"], r["schedule"], int(r["rotation"])): int(r["area"]) for r in rows}
        assert len(a) == len(rows) == 24
        assert all(
            int(r["seed"]) == seed
            and int(r["exposure"]) == 310
            and int(r["tx"]) == 24
            and int(r["rx"]) == 120
            for r in rows
        )
        v = [sum(a[t, "sync", j] - a[t, "even", j] for j in range(6)) for t in ix[:2]]
        data.append([*v, v[1] - v[0]])
    x = np.array(data, dtype=float) * 100 / 1860
    n = len(keys)
    t, p = ttest_1samp(x, 0, axis=0)
    adj = np.empty(3)
    rank = np.argsort(p)
    adj[rank] = np.minimum(1, np.maximum.accumulate(p[rank] * np.arange(3, 0, -1)))
    rng = np.random.default_rng(5500000)
    draws = np.concatenate([x[rng.integers(0, n, (250, n))].mean(axis=1) for _ in range(40)])
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / "by_seed.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["seed"] + ix)
        w.writerows([s, *v] for s, v in zip(keys, data))
    with (dest / "tests.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "comparison",
                "n",
                "mean_pp",
                "low",
                "high",
                "positive",
                "tie",
                "negative",
                "dz",
                "t",
                "p",
                "holm",
            ]
        )
        for j, name in enumerate(ix):
            d = x[:, j]
            w.writerow(
                [
                    name,
                    n,
                    d.mean(),
                    lo[j],
                    hi[j],
                    sum(d > 0),
                    sum(d == 0),
                    sum(d < 0),
                    d.mean() / d.std(ddof=1),
                    t[j],
                    p[j],
                    adj[j],
                ]
            )
    print((dest / "tests.csv").read_text())


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), Path(sys.argv[2]))

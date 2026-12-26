import csv, gzip
from pathlib import Path
import numpy as np
from numba import njit
from src.model import Case, scenario, simulate


@njit(cache=True)
def reserve(x, y, phase, cur, deadline):
    n = x.shape[0]
    m = y.shape[0]
    base = x.copy()

    know = np.full((n, m), -1, np.int64)
    own = np.zeros(n, np.int64)
    dest = np.full(n, -1, np.int64)
    known_done = np.zeros(m, np.bool_)
    announced = np.full((n, m), -1, np.int64)
    fresh = np.zeros(n, np.bool_)
    packets = dups = changes = repeat = stale = area = 0
    walked = 0.0
    for t in range(deadline):
        area += m - known_done.sum()
        prior = np.zeros(m, np.int64)
        for i in range(n):
            if dest[i] >= 0:
                prior[dest[i]] += 1

        for j in range(n):
            if fresh[j]:
                for a in range(m):
                    v = announced[j, a]
                    if v < 0:
                        continue
                    for i in range(n):
                        if i != j and (know[i, a] < 0 or know[i, a] > v):
                            know[i, a] = v
        active = np.zeros(m, np.int64)
        for i in range(n):
            old = dest[i]
            if old < 0 or know[i, old] != own[i]:
                d = 1e20
                best = -1
                for a in range(m):
                    if know[i, a] != -1:
                        continue
                    u = x if cur else base
                    ds = (u[i, 0] - y[a, 0]) ** 2 + (u[i, 1] - y[a, 1]) ** 2
                    if ds < d:
                        d = ds
                        best = a
                dest[i] = best
                if best >= 0:
                    own[i] = 1 + n * t + i
                    know[i, best] = own[i]
                    if old >= 0:
                        changes += 1
                        if prior[best] > 0 and not known_done[best]:
                            repeat += 1
                        if known_done[best]:
                            stale += 1
            if dest[i] >= 0:
                active[dest[i]] += 1
        for a in range(m):
            dups += max(0, active[a] - 1)
        for i in range(n):
            fresh[i] = t % 8 == phase[i]
            if fresh[i]:
                packets += 1
                for a in range(m):
                    announced[i, a] = know[i, a] if know[i, a] == 0 or a == dest[i] else -1
        for i in range(n):
            a = dest[i]
            if a < 0:
                continue
            u = y[a, 0] - x[i, 0]
            v = y[a, 1] - x[i, 1]
            d = np.sqrt(u * u + v * v)
            walked += min(d, 1.0)
            if d <= 1:
                x[i, :] = y[a, :]
                base[i, :] = x[i, :]
                dest[i] = -1
                known_done[a] = True
                know[i, a] = 0
            else:
                x[i, 0] += u / d
                x[i, 1] += v / d
    assert packets == n * deadline // 8
    return (
        area / (m * deadline),
        known_done.sum() / m,
        dups,
        walked,
        changes,
        repeat,
        stale,
        packets,
    )


names = [
    "loss",
    "completion",
    "duplicate_time",
    "distance",
    "changes",
    "repeat",
    "stale",
    "offered",
]


def trial(seed, f, sch, r, cur):
    c = Case(
        seed=seed,
        n=20,
        policy="reserve",
        horizon=48,
        rotation=r,
        schedule=sch,
        layout="uniform",
    )
    x, y, _, _, p, *_ = scenario(c)
    x = (x - 6 * np.sqrt(c.n)) * f + 6 * np.sqrt(c.n)
    return dict(zip(names, reserve(x, y, p[0], cur, 48), strict=True))


def check():
    k = 0
    for seed in range(4):
        for f, lay in [(0.12, "depot"), (1.0, "uniform")]:
            for s in ("sync", "even"):
                for r in range(8):
                    a = simulate(
                        Case(
                            seed=seed,
                            n=20,
                            policy="reserve",
                            horizon=48,
                            rotation=r,
                            schedule=s,
                            layout=lay,
                        )
                    )
                    b = trial(seed, f, s, r, False)
                    for name in (
                        "loss",
                        "completion",
                        "duplicate_time",
                        "distance",
                        "changes",
                        "offered",
                    ):
                        assert abs(a[name] - b[name]) < 1.0e-8, (
                            seed,
                            f,
                            s,
                            r,
                            name,
                            a[name],
                            b[name],
                        )
                    k += 1
    print("development checks passed", k, flush=True)


if __name__ == "__main__":
    import sys

    check()
    if "--run" in sys.argv:
        dest = Path(sys.argv[sys.argv.index("--run") + 1])
        with gzip.open(dest, "xt", newline="") as fo:
            w = csv.DictWriter(fo, ["seed", "spread", "choice", "schedule", "rotation"] + names)
            w.writeheader()
            for seed in range(60000, 60240):
                for f in [0.12, 0.25, 0.50, 0.75, 1.0]:
                    for cur in (False, True):
                        for sch in ("sync", "even"):
                            for r in range(8):
                                w.writerow(
                                    dict(
                                        seed=seed,
                                        spread=f,
                                        choice="current" if cur else "anchor",
                                        schedule=sch,
                                        rotation=r,
                                        **trial(seed, f, sch, r, cur),
                                    )
                                )
                if seed % 10 == 9:
                    fo.flush()
        print("replication complete", dest)

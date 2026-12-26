import csv, gzip
from pathlib import Path
import numpy as np
from numba import njit
from src.model import Case, scenario
from experiments.follow import names, reserve

RULES = ("id", "initial", "every")


@njit(cache=True)
def priority(t, eta, i, n, rule):

    assert 0 <= t < 256 and t < eta < 256 and 0 <= i < n <= 64
    second = eta if rule == 2 or (rule == 1 and t == 0) else 0
    return 1 + n * (256 * t + second) + i


@njit(cache=True)
def run_ties(x, y, phase, rule, deadline):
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
                    u = base
                    ds = (u[i, 0] - y[a, 0]) ** 2 + (u[i, 1] - y[a, 1]) ** 2
                    if ds < d:
                        d = ds
                        best = a
                dest[i] = best
                if best >= 0:
                    dx = x[i, 0] - y[best, 0]
                    dy = x[i, 1] - y[best, 1]
                    eta = t + max(1, int(np.ceil(np.sqrt(dx * dx + dy * dy))))
                    own[i] = priority(t, eta, i, n, rule)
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


def run(path):
    with gzip.open(path, "xt", newline="") as file:
        w = csv.writer(file)
        w.writerow(["seed", "layout", "schedule", "rotation", "rule"] + names)
        count = 0
        for seed in range(80000, 80240):
            for layout in ("depot", "uniform"):
                for sch in ("even", "sync"):
                    for r in range(8):
                        c = Case(
                            seed=seed,
                            n=20,
                            policy="reserve",
                            schedule=sch,
                            layout=layout,
                            horizon=48,
                            rotation=r,
                        )
                        x, y, _, _, p, *_ = scenario(c)
                        ref = reserve(x.copy(), y, p[0], False, 48)
                        for rule, name in enumerate(RULES):
                            outcome = run_ties(x.copy(), y, p[0], rule, 48)
                            if rule == 0:
                                np.testing.assert_allclose(outcome, ref, rtol=0.0, atol=1.0e-8)
                            assert outcome[-1] == 120
                            w.writerow([seed, layout, sch, r, name, *outcome])
                            count += 1
            if seed % 10 == 9:
                file.flush()
    assert count == 23040
    print(count, "rows, all 7680 ID controls verified")


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]))

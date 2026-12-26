from pathlib import Path
import gzip, csv
import numpy as np
from numba import njit
from src.model import Case, scenario
from experiments.follow import reserve


@njit(cache=True)
def counterfactual(x, y, phase, intervention):
    n, m = len(x), len(y)
    base = x.copy()
    record = np.full((n, m), -1, np.int64)
    eta = np.full((n, m), 9999, np.int64)
    myorder = np.zeros(n, np.int64)
    myarrival = np.zeros(n, np.int64)
    dest = np.full(n, -1, np.int64)
    first = np.zeros(m, np.bool_)
    packets = np.full((n, m), -1, np.int64)
    arrival = np.zeros(n, np.int64)
    fresh = np.zeros(n, np.bool_)
    heard = np.full((n, n), -1, np.int64)
    hold = np.full(n, -1, np.int64)
    fast_on = np.zeros(n, np.bool_)
    offers = excess = area = extra = idle = 0
    walked = 0.0
    for t in range(48):
        area += m - first.sum()
        for j in range(n):
            if fresh[j]:
                for i in range(n):
                    if i == j:
                        continue
                    heard[i, j] = t - 1
                    for a in range(m):
                        v = packets[j, a]
                        if v >= 0 and (record[i, a] < 0 or record[i, a] > v):
                            record[i, a] = v
                            eta[i, a] = arrival[j]
        active = np.zeros(m, np.int64)
        for i in range(n):
            old = dest[i]
            if old >= 0 and record[i, old] != myorder[i]:
                if intervention == 1 and record[i, old] > 0 and myarrival[i] < eta[i, old]:
                    if not fast_on[i]:
                        extra += 1
                    fast_on[i] = True
                else:
                    dest[i] = -1
                    if intervention == 2:
                        hold[i] = t - 1
            if dest[i] < 0:
                if intervention == 2 and hold[i] >= 0:
                    ready = True
                    for j in range(n):
                        if i != j and heard[i, j] < hold[i]:
                            ready = False
                    if not ready:
                        idle += 1
                        continue
                    hold[i] = -1
                best = -1
                d = 1.0e20
                for a in range(m):
                    if record[i, a] != -1:
                        continue
                    d2 = (base[i, 0] - y[a, 0]) ** 2 + (base[i, 1] - y[a, 1]) ** 2
                    if d2 < d:
                        d = d2
                        best = a
                if best >= 0:
                    dest[i] = best
                    fast_on[i] = False
                    myorder[i] = 1 + n * t + i
                    myarrival[i] = t + max(
                        1,
                        int(
                            np.ceil(
                                np.sqrt(
                                    (x[i, 0] - y[best, 0]) ** 2 + (x[i, 1] - y[best, 1]) ** 2
                                )
                            )
                        ),
                    )
                    record[i, best] = myorder[i]
                    eta[i, best] = myarrival[i]
            if dest[i] >= 0:
                active[dest[i]] += 1
        for a in range(m):
            excess += max(0, active[a] - 1)
        for i in range(n):
            fresh[i] = t % 8 == phase[i]
            if fresh[i]:
                offers += 1
                arrival[i] = myarrival[i]
                for a in range(m):
                    packets[i, a] = (
                        myorder[i] if dest[i] == a else (0 if record[i, a] == 0 else -1)
                    )
        for i in range(n):
            a = dest[i]
            if a < 0:
                continue
            dx = y[a, 0] - x[i, 0]
            dy = y[a, 1] - x[i, 1]
            d = np.sqrt(dx * dx + dy * dy)
            walked += min(d, 1.0)
            if d <= 1:
                x[i, :] = y[a, :]
                base[i, :] = x[i, :]
                dest[i] = -1
                first[a] = True
                record[i, a] = 0
            else:
                x[i, 0] += dx / d
                x[i, 1] += dy / d
    return area / (48 * m), first.sum() / m, excess, walked, extra, idle, offers


def main(path):
    with gzip.open(path, "xt", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(
            [
                "seed",
                "layout",
                "schedule",
                "rotation",
                "rule",
                "loss",
                "completion",
                "duplicate_time",
                "distance",
                "fast",
                "idle",
                "offered",
            ]
        )
        for seed in range(70000, 70160):
            for layout in ("depot", "uniform"):
                for s in ("sync", "even"):
                    for r in range(8):
                        x, y, _, _, p, *_ = scenario(
                            Case(
                                seed=seed,
                                n=20,
                                horizon=48,
                                policy="reserve",
                                layout=layout,
                                schedule=s,
                                rotation=r,
                            )
                        )
                        ref = reserve(x.copy(), y, p[0], False, 48)
                        for z, name in enumerate(["original", "faster", "wait"]):
                            v = counterfactual(x.copy(), y, p[0], z)
                            if z == 0 or (z == 2 and s == "sync"):
                                assert np.allclose(v[:4], ref[:4], atol=1.0e-8, rtol=0)
                            assert v[-1] == 120 and (z != 2 or s != "sync" or v[5] == 0)
                            w.writerow([seed, layout, s, r, name, *v])
            if seed % 10 == 9:
                fo.flush()
    print("15360 complete, controls passed")


if __name__ == "__main__":
    import sys

    main(Path(sys.argv[1]))

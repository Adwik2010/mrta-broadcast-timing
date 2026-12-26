import csv, gzip
from pathlib import Path
import numpy as np
from numba import njit
import io, sys


@njit(cache=False)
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
    prefix = 0.0
    visit = np.full(m, deadline, np.int64)
    for t in range(deadline):
        alive = not known_done.all()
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
            if alive:
                prefix += min(d, 1.0)
            if d <= 1:
                x[i, :] = y[a, :]
                base[i, :] = x[i, :]
                dest[i] = -1
                if not known_done[a]:
                    visit[a] = t + 1
                known_done[a] = True
                know[i, a] = 0
            else:
                x[i, 0] += u / d
                x[i, 1] += v / d
    assert packets == n * deadline // 8
    return area, walked, prefix, visit


def audit(out):
    reference = {}
    with gzip.open("results/raw/follow.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            if row["choice"] == "anchor" and float(row["spread"]) in (0.12, 1):
                reference[
                    int(row["seed"]),
                    float(row["spread"]),
                    row["schedule"],
                    int(row["rotation"]),
                ] = float(row["loss"]) * 1920, float(row["distance"])
    out.mkdir(parents=True, exist_ok=False)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(
        ["seed", "width", "schedule", "draw", "rotation", "area", "distance", "to_service"]
        + ["job" + str(i) for i in range(40)]
    )
    text = []

    def note(*args):
        text.append(" ".join(str(v) for v in args))

    for width in (0.12, 1.0):
        groups = 1 if width == 0.12 else 12
        gap = np.zeros((240, groups, 7))
        for k, seed in enumerate(range(60000, 60240)):
            side = 12 * np.sqrt(20)
            x0 = np.random.default_rng([seed, 1]).random((20, 2)) * side
            x = (x0 - side / 2) * width + side / 2
            y = np.random.default_rng([seed, 2]).random((40, 2)) * side
            for j in range(-1, groups):
                if j == -1:
                    phases = np.zeros(20, np.int64)
                else:
                    phases = (
                        np.random.default_rng(
                            [seed, 6] if j == 0 else [seed, 8765, j]
                        ).permutation(20)
                        * 8
                        // 20
                    )
                sch = "sync" if j < 0 else "even"
                sample = []
                for r in range(8):
                    a, b, c, d = reserve(x.copy(), y, (phases + r) % 8, False, 48)
                    assert a == sum(d)
                    if j < 1:
                        A, B = reference[seed, width, sch, r]
                        assert abs(a - A) < 1e-7 and abs(b - B) < 1e-7
                    w.writerow([seed, width, sch, j, r, a, b, c, *d])
                    sample.append([a, b, c, *np.sort(d).reshape(4, 10).sum(1)])
                if j < 0:
                    control = np.mean(sample, axis=0)
                else:
                    gap[k, j] = control - np.mean(sample, axis=0)
        main = gap[:, 0, :]
        z = main.mean(axis=0)
        note(
            "width",
            width,
            "mean sync minus even for area, distance, distance through final service, ordered service groups",
            z.tolist(),
        )
        note(
            "joint delay and shorter paths at service cutoff",
            sum((main[:, 0] < 0) & (main[:, 2] > 0)),
        )
        if groups > 1:
            rng = np.random.default_rng(5500001)
            a = main[rng.integers(240, size=(10000, 240))].mean(axis=1)
            assert max(a[:, 0]) < 0
            note(
                "last ten share of mean area gap and post hoc 95% interval",
                z[-1] / z[0],
                np.percentile(a[:, -1] / a[:, 0], [2.5, 97.5]).tolist(),
            )
            note(
                "mean over 11 additional ranks in pp and travel",
                gap[:, 1:, 0].mean() / 19.2,
                gap[:, 1:, 1].mean(),
            )
            note(
                "joint tradeoff on every draw",
                ((gap[:, :, 0] < 0) & (gap[:, :, 1] > 1.0e-10)).all(axis=1).sum(),
            )
    assert len(buf.getvalue().splitlines()) == 28801
    (out / "records.csv.gz").write_bytes(
        gzip.compress(buf.getvalue().encode(), compresslevel=6, mtime=0)
    )
    (out / "summary.txt").write_bytes(("\n".join(text) + "\n").encode())
    print(*text, sep="\n")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))

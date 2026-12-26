import argparse
import csv
import gzip
from hashlib import sha256
import io
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from launch_stress import stress as base
from proximity.study import detect, slot

N, P, H = base.N, base.P, base.H
HALF = 6 * np.sqrt(N)
AREA = 40 * H
PILOT = range(159996, 160000)
TRAIN = range(140000, 140192)
TEST = range(160000, 160160)
PLACES = ("centered", "translated")
ARMS = ("gate", "even", "position")
GRID = tuple(i / 10 for i in range(11))
CHANNELS = base.CHANNELS
MEASURES = ("loss", "distance", "completion", "pdr", "delay")
KEYS = ("seed", "placement", "channel", "schedule", "q", "rotation")
FILES = (
    "location_check/plan.md",
    "location_check/study.py",
    "location_check/test_location.py",
    "launch_stress/stress.py",
    "proximity/study.py",
    "src/model.py",
    "experiments/follow.py",
)
PILOT_FILES = ("pilot.csv.gz", "pilot_launch.csv")
FIT_FILES = ("frozen.sha256", "tuning.csv.gz", "tuning_launch.csv", "grid.csv", "selection.csv")
OUTPUTS = (
    "selected.sha256",
    "evaluation.csv.gz",
    "evaluation_launch.csv",
    "means.csv",
    "summary.csv",
)


def digest(paths):
    return "".join(f"{sha256(path.read_bytes()).hexdigest()}  {name}\n" for name, path in paths)


def frozen(d):
    return digest([(p, ROOT / p) for p in FILES] + [("data/" + p, d / p) for p in PILOT_FILES])


def hashes(d, names):
    return digest((name, d / name) for name in names)


def write_hash(d, name, content):
    with (d / name).open("x", encoding="ascii", newline="") as f:
        f.write(content)


def position_bits(pos, q):

    assert q in GRID
    if q == 0:
        return np.zeros(N, dtype=bool)
    return np.max(np.abs(pos - HALF), axis=1) <= HALF * q


def setups(seed):
    args, centered, spread, offset, flags = base.setup(seed)
    extent = HALF * (1 - spread)
    shift = np.random.default_rng([seed, 18]).uniform(-extent, extent, 2)
    for place, delta in zip(PLACES, (np.zeros(2), shift), strict=True):
        pos = centered + delta
        assert np.all((pos >= 0) & (pos <= 2 * HALF))
        assert np.array_equal(detect(pos, 4), flags[0])
        yield place, delta, pos, args, spread, offset, flags[0]


def writer(stream, names):
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(names)
    return out


def encode(digits):
    return "".join(str(int(x)) for x in digits)


def campaign(d, name, seeds, grid, fitting=False):
    count = 0
    with (
        (d / f"{name}.csv.gz").open("xb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz,
        io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream,
        (d / f"{name}_launch.csv").open("x", encoding="utf-8", newline="") as log,
    ):
        runs = writer(stream, (*KEYS, "area", *base.METRICS))
        meta = writer(
            log,
            (
                "seed",
                "placement",
                "spread",
                "dx",
                "dy",
                "q",
                "peer_bits",
                "position_bits",
                "gate",
                "even",
                "position",
            ),
        )
        for seed in seeds:
            for place, delta, pos, args, spread, offset, bits in setups(seed):
                for q in grid:
                    loc = position_bits(pos, q)
                    offset["position"] = slot(loc, offset["even"])
                    meta.writerow(
                        (
                            seed,
                            place,
                            spread,
                            *delta,
                            q,
                            encode(bits),
                            encode(loc),
                            *(encode(offset[a]) for a in ARMS),
                        )
                    )
                    for ch in ("ideal",) if fitting else CHANNELS:
                        for arm in ("position",) if fitting else ARMS:
                            for r in range(P):
                                phase = (offset[arm] + r) % P
                                values = base.run(args, pos, phase, ch)
                                area = round(AREA * values["loss"])
                                assert area / AREA == values["loss"]
                                runs.writerow(
                                    (seed, place, ch, arm, q, r, area, *values.values())
                                )
                                count += 1
                if fitting:
                    break
    expected = len(seeds) * len(grid) * P * (1 if fitting else 12)
    assert count == expected
    print(name, count, "complete runs", flush=True)


def select(d):
    totals = np.zeros((len(GRID), 2))
    with gzip.open(d / "tuning.csv.gz", "rt", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        for seed in TRAIN:
            for j, q in enumerate(GRID):
                for r in range(P):
                    row = next(rows)
                    key = (seed, "centered", "ideal", "position", q, r)
                    assert tuple(row[k] for k in KEYS) == tuple(map(str, key))
                    totals[j] += (int(row["area"]), float(row["distance"]))
        assert next(rows, None) is None
    best = np.argmin(totals[:, 0])
    with (d / "grid.csv").open("x", encoding="utf-8", newline="") as f:
        out = writer(f, ("q", "total_area", "loss", "distance", "selected"))
        for j, (a, b) in enumerate(totals):
            out.writerow(
                (GRID[j], int(a), a / (AREA * len(TRAIN) * P), b / (len(TRAIN) * P), j == best)
            )
    with (d / "selection.csv").open("x", encoding="utf-8", newline="") as f:
        out = writer(f, ("q", "is_even", "is_sync"))
        out.writerow((GRID[best], best == 10, best == 0))
    print("Frozen q", GRID[best], "even", best == 10, "sync", best == 0, flush=True)


def read_q(d):
    assert frozen(d) == (d / "frozen.sha256").read_text()
    assert hashes(d, FIT_FILES) == (d / "selected.sha256").read_text()
    with (d / "selection.csv").open(encoding="utf-8") as f:
        (selected,) = csv.DictReader(f)
    return float(selected["q"])


def analyze(d, q):
    n = len(TEST)
    values = np.zeros((n, 2, 2, 3, len(MEASURES)))
    with (
        gzip.open(d / "evaluation.csv.gz", "rt", encoding="utf-8") as f,
        (d / "means.csv").open("x", encoding="utf-8", newline="") as dest,
    ):
        rows = csv.DictReader(f)
        means = writer(dest, (*KEYS[:4], *MEASURES))
        for i, j, k, l in np.ndindex(values.shape[:-1]):
            key = TEST[i], PLACES[j], CHANNELS[k], ARMS[l]
            area = 0
            for r in range(P):
                row = next(rows)
                assert tuple(row[x] for x in KEYS) == tuple(map(str, (*key, q, r)))
                values[i, j, k, l] += np.array([float(row[m]) for m in MEASURES]) / P
                area += int(row["area"])
            values[i, j, k, l, 0] = area / (AREA * P)
            means.writerow((*key, *values[i, j, k, l]))
        assert next(rows, None) is None
    assert np.isfinite(values).all()
    samples = np.random.default_rng(160160).integers(0, n, size=(10000, n))
    counts = np.zeros((len(samples), n))
    np.add.at(counts, (np.arange(len(samples))[:, None], samples), 1.0)
    assert (counts.sum(axis=1) == n).all()
    contrasts = ((0, 1), (0, 2), (2, 1))
    with (d / "summary.csv").open("x", encoding="utf-8", newline="") as f:
        out = writer(
            f,
            (
                "placement",
                "channel",
                "schedule",
                "reference",
                "metric",
                "mean",
                "lower",
                "upper",
            ),
        )
        for a, b in ((0, None), (1, None), (2, None), *contrasts):
            v = values[:, :, :, a, :]
            places = PLACES
            if b is not None:
                v = v - values[:, :, :, b, :]
                v = np.concatenate((v, v[:, 1:2] - v[:, 0:1]), axis=1)
                places = (*places, "translated_minus_centered")
            draws = ((counts @ v.reshape(n, -1)) / n).reshape(len(samples), *v.shape[1:])
            low, high = np.quantile(draws, [0.025, 0.975], axis=0, method="linear")
            est = v.mean(axis=0)
            for j, k, l in np.ndindex(est.shape):
                ref = "absolute" if b is None else ARMS[b]
                out.writerow(
                    (
                        places[j],
                        CHANNELS[k],
                        ARMS[a],
                        ref,
                        MEASURES[l],
                        est[j, k, l],
                        low[j, k, l],
                        high[j, k, l],
                    )
                )


def main(d):
    tests = unittest.defaultTestLoader.loadTestsFromName("location_check.test_location")
    if not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful():
        raise RuntimeError("Preflight failed")
    d.mkdir(parents=True, exist_ok=False)
    campaign(d, "pilot", PILOT, (0.5,))
    write_hash(d, "frozen.sha256", frozen(d))
    campaign(d, "tuning", TRAIN, GRID, True)
    select(d)
    write_hash(d, "selected.sha256", hashes(d, FIT_FILES))
    q = read_q(d)
    campaign(d, "evaluation", TEST, (q,))
    analyze(d, q)
    write_hash(d, "results.sha256", hashes(d, OUTPUTS))
    print("Completed", d, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    parser = argparse.ArgumentParser(
        description="Explore launch proximity against an absolute-position prior."
    )
    parser.add_argument("directory", type=Path, help="New directory for all records")
    args = parser.parse_args()
    main(args.directory)

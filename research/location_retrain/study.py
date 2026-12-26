import argparse
import csv
import gzip
import io
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from location_check import study as old
from experiments.follow import reserve, names

PILOT = range(169998, 170000)
TRAIN = range(160000, 160160)
TEST = range(170000, 170160)
SETTINGS = tuple((p, c) for p in old.PLACES for c in old.CHANNELS)
GRID = old.GRID
ARMS = ("gate", "even", "fixed", "refit")
FILES = (
    "location_retrain/plan.md",
    "location_retrain/study.py",
    "location_check/study.py",
    "launch_stress/stress.py",
    "src/model.py",
    "experiments/follow.py",
    "proximity/study.py",
)
LOCK = ("frozen.sha256", "training.csv.gz", "training_launch.csv", "grid.csv", "selection.csv")
RESULT = ("selected.sha256", "evaluation.csv.gz", "evaluation_launch.csv")


def checks():
    assert TRAIN == old.TEST
    assert set(TEST).isdisjoint(TRAIN) and set(PILOT).isdisjoint(set(TRAIN) | set(TEST))
    assert len(SETTINGS) == len(set(SETTINGS)) == 4
    assert GRID == tuple(x / 10 for x in range(11))
    assert np.argmin(np.array([3, 1, 1])) == 1
    n = 0
    for seed in PILOT:
        for _, _, pos, args, _, offset, _ in old.setups(seed):
            for j, q in enumerate(GRID):
                allowed = old.position_bits(pos, q)
                expected = [
                    int(j > 0 and max(abs(x / old.HALF - 1), abs(y / old.HALF - 1)) <= q)
                    for x, y in pos
                ]
                np.testing.assert_array_equal(allowed, expected)
                phase = old.slot(allowed, offset["even"])
                if j in (0, 10):
                    np.testing.assert_array_equal(phase, offset["even" if j else "sync"])
                direct = old.base.run(args, pos, phase, "ideal")
                other = dict(
                    zip(names, reserve(pos.copy(), args[1], phase, False, 48), strict=True)
                )
                for metric in ("loss", "distance", "completion"):
                    assert abs(direct[metric] - other[metric]) < 1e-8
                n += 1
    print("Preflight on", n, "grid cases passed", flush=True)


def campaign(d, name, seeds, chosen=None):
    n = 0
    totals = {s: np.zeros((11, 2)) for s in SETTINGS}
    with (
        (d / f"{name}.csv.gz").open("xb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz,
        io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream,
        (d / f"{name}_launch.csv").open("x", encoding="utf-8", newline="") as meta,
    ):
        out = old.writer(stream, (*old.KEYS, "area", *old.base.METRICS))
        launch = old.writer(
            meta,
            (
                "seed",
                "placement",
                "spread",
                "dx",
                "dy",
                "gate",
                "even",
                *(f"q{j}" for j in range(11)),
            ),
        )
        for seed in seeds:
            for place, delta, pos, args, spread, offset, bits in old.setups(seed):
                grid = [old.slot(old.position_bits(pos, q), offset["even"]) for q in GRID]
                launch.writerow(
                    (
                        seed,
                        place,
                        spread,
                        *delta,
                        *(old.encode(x) for x in (offset["gate"], offset["even"], *grid)),
                    )
                )
                for ch in old.CHANNELS:
                    if chosen is None:
                        choices = [("position", q, grid[j]) for j, q in enumerate(GRID)]
                    else:
                        j = GRID.index(chosen[place, ch])
                        choices = [
                            ("gate", "", offset["gate"]),
                            ("even", 1.0, offset["even"]),
                            ("fixed", 0.3, grid[3]),
                            ("refit", GRID[j], grid[j]),
                        ]
                    for index, (arm, q, slots) in enumerate(choices):
                        for r in range(8):
                            rec = old.base.run(args, pos, (slots + r) % 8, ch)
                            area = round(1920 * rec["loss"])
                            assert area / 1920 == rec["loss"]
                            out.writerow((seed, place, ch, arm, q, r, area, *rec.values()))
                            n += 1
                            if chosen is None:
                                totals[place, ch][index] += (area, rec["distance"])
    assert n == len(seeds) * 4 * 8 * (11 if chosen is None else 4)
    print(name, n, "runs", flush=True)
    return totals


def select(d, totals):
    with (
        (d / "grid.csv").open("x", encoding="utf-8", newline="") as f,
        (d / "selection.csv").open("x", encoding="utf-8", newline="") as g,
    ):
        out = old.writer(
            f, ("placement", "channel", "q", "area", "loss", "distance", "selected")
        )
        best = old.writer(g, ("placement", "channel", "q", "is_even", "is_sync"))
        for setting in SETTINGS:
            data = totals[setting]
            k = int(np.argmin(data[:, 0]))
            for j, (area, dist) in enumerate(data):
                out.writerow(
                    (
                        *setting,
                        GRID[j],
                        int(area),
                        area / (1920 * 8 * 160),
                        dist / (8 * 160),
                        j == k,
                    )
                )
            best.writerow((*setting, GRID[k], k == 10, k == 0))


def freeze(d):
    return old.digest(
        [(p, ROOT / p) for p in FILES]
        + [("data/" + p, d / p) for p in ("pilot.csv.gz", "pilot_launch.csv")]
    )


def read_choice(d):
    assert freeze(d) == (d / "frozen.sha256").read_text()
    assert old.hashes(d, LOCK) == (d / "selected.sha256").read_text()
    with (d / "selection.csv").open(encoding="utf-8") as f:
        result = {(r["placement"], r["channel"]): float(r["q"]) for r in csv.DictReader(f)}
    assert set(result) == set(SETTINGS)
    return result


def run(d):
    checks()
    d.mkdir(parents=True, exist_ok=False)
    campaign(d, "pilot", PILOT)
    old.write_hash(d, "frozen.sha256", freeze(d))
    select(d, campaign(d, "training", TRAIN))
    old.write_hash(d, "selected.sha256", old.hashes(d, LOCK))
    choices = read_choice(d)
    print("Locked before evaluation", choices, flush=True)
    campaign(d, "evaluation", TEST, choices)
    old.write_hash(d, "results.sha256", old.hashes(d, RESULT))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    parser = argparse.ArgumentParser(
        description="Calibrate position rules on exposed launches and score on fresh seeds."
    )
    parser.add_argument("directory", type=Path, help="New directory to receive run data")
    run(parser.parse_args().directory)

import csv
from collections import defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
from math import dist, sqrt
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t


HERE = Path(__file__).resolve().parent
DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data"
SEEDS = range(130000, 130240)
SPREADS = ["0.12", "0.25", "0.5", "0.75", "1.0"]
ARMS = ["gate", "gate2", "gate8", "even", "sync", "shuffled"]


def check_launch():
    with (DIR / "launch.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    offsets = {}
    for row in rows:
        key = int(row["seed"]), row["spread"], row["schedule"]
        assert key not in offsets
        offsets[key] = row["bits"], row["offsets"]
    assert len(offsets) == 7200
    for seed in SEEDS:
        x = np.random.default_rng([seed, 1]).random((20, 2))
        ranks = np.random.default_rng([seed, 6]).permutation(20)
        perm = np.random.default_rng([seed, 13]).permutation(20)
        for spread in SPREADS:
            second = [
                sorted(dist(p, q) for j, q in enumerate(x) if i != j)[1]
                * 12
                * sqrt(20)
                * float(spread)
                for i, p in enumerate(x)
            ]
            for arm in ARMS:
                threshold = dict(sync=-1, even=1000, gate=4, gate2=2, gate8=8, shuffled=4)[arm]
                order = perm if arm == "shuffled" else range(20)
                bits = "".join("1" if second[j] <= threshold else "0" for j in order)
                phases = "".join(
                    str(int(bit) * int(rank) * 8 // 20)
                    for bit, rank in zip(bits, ranks, strict=True)
                )
                assert offsets[seed, spread, arm] == (bits, phases)
    for spread in SPREADS:
        data = [offsets[i, spread, "gate"] for i in SEEDS]
        print(
            spread,
            "positive observations",
            sum(b.count("1") for b, _ in data),
            "nonzero slots",
            sum(20 - p.count("0") for _, p in data),
        )
    return offsets


def check_areas(offsets):
    areas, seen = defaultdict(int), set()
    with gzip.open(DIR / "runs.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = int(r["seed"]), r["spread"], r["schedule"]
            rot = int(r["rotation"])
            assert (key, rot) not in seen and 0 <= rot < 8
            seen.add((key, rot))
            _, slots = offsets[key]
            assert int(r["offered"]) == 120 and int(r["receipts_by_H"]) == 2280
            assert int(r["receipts_before_H"]) == 19 * (120 - slots.count(str(7 - rot)))
            area = int(r["area"])
            assert 0 <= area <= 1920 and float(r["loss"]) == area / 1920
            areas[key] += area
    assert len(seen) == 57600
    result = {}
    for arm in ARMS:
        for spread in SPREADS:
            result[spread, arm] = np.array([areas[i, spread, arm] for i in SEEDS]) / 15360
        result["mixture", arm] = (result["0.12", arm] + result["1.0", arm]) / 2
    return result, areas


def check_intervals(values):
    draws = np.random.default_rng(130240).integers(0, 240, (10000, 240))
    tests = 0
    with (DIR / "summary.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["metric"] != "loss":
                continue
            spread, arm, ref = r["spread"], r["schedule"], r["reference"]
            d = values[spread, arm].copy()
            if ref != "absolute":
                d -= values[spread, ref]
            lo, hi = np.percentile(d[draws].mean(axis=1), [2.5, 97.5])
            actual = [float(r[key]) for key in ["mean", "lower", "upper"]]
            np.testing.assert_allclose([d.mean(), lo, hi], actual, rtol=0.0, atol=1e-12)
            tests += 1
    assert tests == 102
    print(tests, "waiting means and intervals verified by direct index resampling")


def check_primary(values, areas):
    with (DIR / "primary.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    roots, pvalues = {}, {}
    for r in rows:
        arm = r["reference"]
        d = values["mixture", "gate"] - values["mixture", arm]
        stat = d.mean() * sqrt(240) / d.std(ddof=1)
        pvalues[arm] = 2 * t.sf(abs(stat), 239)
        assert abs(stat - float(r["t"])) < 1e-10
        assert abs(pvalues[arm] / float(r["p"]) - 1) < 1e-10
        a, b = (
            sum(areas[i, j, "gate"] - areas[i, j, arm] for i in SEEDS) for j in ["0.12", "1.0"]
        )
        roots[arm] = Fraction(b, b - a)
        assert (a, b) == (int(r["compact_area"]), int(r["full_area"]))
        assert a + b < 0
    low, high = sorted(pvalues, key=pvalues.get)
    adjusted = {low: 2 * pvalues[low], high: max(2 * pvalues[low], pvalues[high])}
    for row in rows:
        assert abs(adjusted[row["reference"]] / float(row["holm"]) - 1) < 1e-10
    assert f"({roots['sync']}, {roots['even']})" in (DIR / "weights.txt").read_text()
    print("Both paired tests, Holm adjustments and mixture boundaries verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    for line in (HERE / "frozen.sha256").read_text().splitlines():
        digest, path = line.split("  ")
        assert sha256((HERE.parent / path).read_bytes()).hexdigest() == digest
    values, areas = check_areas(check_launch())
    check_intervals(values)
    check_primary(values, areas)

from collections import defaultdict
import csv
from hashlib import sha256
import gzip
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from experiments.follow import reserve, names

METRICS = ("loss", "distance", "completion", "pdr", "delay")
PLACES = ("centered", "translated")
CHANNELS = ("ideal", "fifo")
ARMS = ("gate", "even", "position")


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def check_hashes(d):
    for file in ("frozen.sha256", "selected.sha256", "results.sha256"):
        for line in (d / file).read_text().splitlines():
            digest, name = line.split("  ")
            path = d / name
            if file == "frozen.sha256":
                path = d / Path(name).name if name.startswith("data/") else ROOT / name
            assert sha256(path.read_bytes()).hexdigest() == digest, name


def validate_launch(row):
    seed, q = int(row["seed"]), float(row["q"])

    def rng(i):
        return np.random.default_rng([seed, i])

    side = 12 * np.sqrt(20)
    spread = 0.12 + 0.88 * rng(14).random()
    assert spread == float(row["spread"])
    delta = (
        np.zeros(2)
        if row["placement"] == "centered"
        else ((rng(18).random(2) - 0.5) * side * (1 - spread))
    )
    np.testing.assert_allclose(delta, [float(row["dx"]), float(row["dy"])], atol=1e-12)
    assert np.max(np.abs(delta)) <= side * (1 - spread) / 2
    original = rng(1).random((20, 2)) * side
    pos = (original - side / 2) * spread + side / 2 + delta
    tasks = rng(2).random((40, 2)) * side
    rank = rng(6).permutation(20)
    even = [int(i) * 8 // 20 for i in rank]
    peer = [int(sum(np.hypot(*(a - b)) <= 4 for b in pos) >= 3) for a in pos]
    own = [
        int(q > 0 and max(abs(2 * x / side - 1), abs(2 * y / side - 1)) <= q) for x, y in pos
    ]
    assert list(map(int, row["peer_bits"])) == peer
    assert list(map(int, row["position_bits"])) == own
    for arm, bits in zip(ARMS, (peer, [1] * 20, own), strict=True):
        assert list(map(int, row[arm])) == [a * b for a, b in zip(bits, even, strict=True)]
    return pos, tasks


def validate_queue(row, slots):

    load = np.bincount(slots, minlength=8)
    queue, delivered, useful, delays, waited = [], 0, 0, 0, 0
    capacity = 20 if row["channel"] == "ideal" else 3
    for tick in range(48):
        queue.extend([tick] * load[tick % 8])
        for generation in queue[:capacity]:
            delivered += 19
            useful += 19 * (tick < 47)
            delays += 19 * (tick + 1 - generation)
            waited += 19 * (tick > generation)
        del queue[:capacity]
    assert float(row["served"]) == 120 - len(queue)
    assert float(row["late"]) == len(queue)
    assert float(row["offered"]) == 120 and float(row["offered_bytes"]) == 122880
    assert float(row["overflow"]) == float(row["erased"]) == 0
    assert float(row["delivered"]) == delivered
    assert float(row["pdr"]) == delivered / 2280
    assert float(row["useful_time_copies"]) == useful
    assert float(row["delay"]) == delays / delivered
    assert float(row["waited"]) == waited
    if row["schedule"] == "even":
        assert delivered == 2280 and delays == delivered


def audit_runs(d, name, seeds, grid, fit=False):
    settings = ("centered",) if fit else PLACES
    channels = ("ideal",) if fit else CHANNELS
    arms = ("position",) if fit else ARMS
    launches = rows(d / f"{name}_launch.csv")
    runs = rows(d / f"{name}.csv.gz")
    totals, groups = defaultdict(int), defaultdict(list)
    count = checked = 0
    for seed in seeds:
        for place in settings:
            for q in grid:
                launch = next(launches)
                assert (int(launch["seed"]), launch["placement"], float(launch["q"])) == (
                    seed,
                    place,
                    q,
                )
                pos, tasks = validate_launch(launch)
                for ch in channels:
                    for arm in arms:
                        for rotation in range(8):
                            row = next(runs)
                            assert (
                                int(row["seed"]),
                                row["placement"],
                                row["channel"],
                                row["schedule"],
                                float(row["q"]),
                                int(row["rotation"]),
                            ) == (seed, place, ch, arm, q, rotation)
                            slots = np.array(
                                [(int(x) + rotation) % 8 for x in launch[arm]], dtype=np.int64
                            )
                            validate_queue(row, slots)
                            count += 1
                            assert int(row["area"]) / 1920 == float(row["loss"])
                            if ch == "ideal":
                                test = dict(
                                    zip(
                                        names,
                                        reserve(pos.copy(), tasks, slots, False, 48),
                                        strict=True,
                                    )
                                )
                                for field in (
                                    "distance",
                                    "loss",
                                    "completion",
                                    "changes",
                                    "duplicate_time",
                                ):
                                    assert abs(test[field] - float(row[field])) < 1e-8, (
                                        seed,
                                        place,
                                        ch,
                                        arm,
                                        rotation,
                                        field,
                                    )
                                checked += 1
                            totals[q] += int(row["area"])
                            group = q if fit else (seed, place, ch, arm)
                            groups[group].append([float(row[x]) for x in METRICS])
    assert next(launches, None) is None and next(runs, None) is None
    print(name, count, "queue and", checked, "independent ideal checks passed", flush=True)
    return totals, {k: np.mean(v, axis=0) for k, v in groups.items()}


def audit_estimates(d, values):
    seen = set()
    for row in rows(d / "means.csv"):
        k = int(row["seed"]), row["placement"], row["channel"], row["schedule"]
        assert k not in seen
        seen.add(k)
        np.testing.assert_allclose(
            values[k], [float(row[m]) for m in METRICS], rtol=1e-12, atol=1e-12
        )
    assert seen == set(values)
    samples = np.random.default_rng(160160).integers(0, 160, (10000, 160))
    expected = set()
    for place in (*PLACES, "translated_minus_centered"):
        pairs = [("gate", "even"), ("gate", "position"), ("position", "even")]
        if place in PLACES:
            pairs += [(a, "absolute") for a in ARMS]
        for ch in CHANNELS:
            for a, b in pairs:
                for m in METRICS:
                    expected.add((place, ch, a, b, m))
    for row in rows(d / "summary.csv"):
        place, ch, arm, ref, m = [
            row[k] for k in ("placement", "channel", "schedule", "reference", "metric")
        ]
        expected.remove((place, ch, arm, ref, m))
        i = METRICS.index(m)

        def value(seed, p):
            result = values[seed, p, ch, arm][i]
            return result if ref == "absolute" else result - values[seed, p, ch, ref][i]

        data = np.array(
            [
                value(s, place)
                if place in PLACES
                else value(s, "translated") - value(s, "centered")
                for s in range(160000, 160160)
            ]
        )
        lo, hi = np.percentile(data[samples].mean(axis=1), [2.5, 97.5])
        np.testing.assert_allclose(
            [data.mean(), lo, hi],
            [float(row[k]) for k in ("mean", "lower", "upper")],
            rtol=1e-12,
            atol=1e-11,
        )
    assert not expected
    print(len(values), "seed means and 150 estimates with intervals verified")


def audit(d):
    check_hashes(d)
    audit_runs(d, "pilot", range(159996, 160000), (0.5,))
    grid = [i / 10 for i in range(11)]
    totals, train = audit_runs(d, "tuning", range(140000, 140192), grid, True)
    q = min(grid, key=lambda x: (totals[x], x))
    (selected,) = rows(d / "selection.csv")
    assert selected == {"q": str(q), "is_even": str(q == 1), "is_sync": str(q == 0)}
    for f, row in zip(grid, rows(d / "grid.csv"), strict=True):
        assert f == float(row["q"]) and totals[f] == int(row["total_area"])
        assert row["selected"] == str(f == q)
        np.testing.assert_allclose(
            [float(row[k]) for k in ("loss", "distance")], train[f][:2], rtol=1e-12
        )
    print("Selection verified for q", q)
    _, values = audit_runs(d, "evaluation", range(160000, 160160), (q,))
    audit_estimates(d, values)
    archive = ROOT / "launch_stress/data/runs.csv.gz"
    if archive.exists():
        prior = {
            (r["seed"], r["schedule"], r["rotation"]): r
            for r in rows(archive)
            if r["channel"] == "ideal" and r["schedule"] in ("sync", "even")
        }
        assert len(prior) == 3072
        for row in rows(d / "tuning.csv.gz"):
            if row["q"] in ("0.0", "1.0"):
                arm = "even" if row["q"] == "1.0" else "sync"
                original = prior.pop((row["seed"], arm, row["rotation"]))
                assert all(row[k] == v for k, v in original.items() if k != "schedule")
        assert not prior
        print("3072 tuning endpoints matched the earlier ideal simulator archive")
    else:
        print("Skipped comparison with unavailable launch stress archive")
    launches = list(rows(d / "evaluation_launch.csv"))
    for place in PLACES:
        for field in ("peer_bits", "position_bits"):
            count = sum(r[field].count("1") for r in launches if r["placement"] == place)
            print(place, field, count, "of 3200")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    audit(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data")

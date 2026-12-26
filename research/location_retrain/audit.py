from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from location_check.audit import rows, validate_queue, names, reserve

SETTINGS = [(p, c) for p in ("centered", "translated") for c in ("ideal", "fifo")]
KEYS = ("placement", "channel", "schedule", "reference", "metric")
FIELDS = ("loss", "distance", "completion", "pdr", "delay")
ARMS = ("gate", "even", "fixed", "refit")


def hashes(d):
    for label in ["frozen", "selected", "results", "processed"]:
        for line in (d / (label + ".sha256")).read_text().splitlines():
            h, name = line.split("  ")
            file = d / name
            if label == "frozen":
                file = d / Path(name).name if name.startswith("data/") else ROOT / name
            assert h == sha256(file.read_bytes()).hexdigest(), name


def geometry(launch, seed, place):
    assert int(launch["seed"]) == seed and launch["placement"] == place

    def rng(k):
        return np.random.default_rng([seed, k])

    width = 12 * np.sqrt(20)
    spread = 0.12 + 0.88 * rng(14).random()
    delta = (
        (rng(18).random(2) - 0.5) * width * (1 - spread)
        if place == "translated"
        else np.zeros(2)
    )
    np.testing.assert_allclose(
        [spread, *delta], [float(launch[x]) for x in ("spread", "dx", "dy")], atol=1e-12
    )
    pos = (rng(1).random((20, 2)) * width - width / 2) * spread + width / 2 + delta
    tasks = rng(2).random((40, 2)) * width
    even = rng(6).permutation(20) * 8 // 20
    assert list(even) == list(map(int, launch["even"]))
    close = [sum(np.hypot(*(p - q)) <= 4 for q in pos) >= 3 for p in pos]
    assert list(even * close) == list(map(int, launch["gate"]))
    for j in range(11):
        ok = [j > 0 and all(abs(2 * x / width - 1) <= j / 10 for x in p) for p in pos]
        assert list(even * ok) == list(map(int, launch[f"q{j}"]))
    return pos, tasks


def audit_runs(d, stage, seeds, choices=None):
    launches = rows(d / f"{stage}_launch.csv")
    runs = rows(d / f"{stage}.csv.gz")
    earlier = {}
    if stage == "training":
        for r in rows(ROOT / "location_check/data/evaluation.csv.gz"):
            if r["schedule"] != "gate":
                earlier[
                    int(r["seed"]),
                    r["placement"],
                    r["channel"],
                    3 if r["schedule"] == "position" else 10,
                    int(r["rotation"]),
                ] = r
        assert len(earlier) == 10240
    data = defaultdict(list)
    cnt = alt = 0
    for seed in seeds:
        logs = {}
        for p, c in SETTINGS:
            if p not in logs:
                log = next(launches)
                logs[p] = log, *geometry(log, seed, p)
            log, pos, tasks = logs[p]
            if choices is None:
                cases = [("position", j) for j in range(11)]
            else:
                cases = list(zip(ARMS, (None, 10, 3, choices[p, c]), strict=True))
            for a, j in cases:
                phase = list(map(int, log["gate" if j is None else f"q{j}"]))
                for rot in range(8):
                    r = next(runs)
                    assert (
                        int(r["seed"]),
                        r["placement"],
                        r["channel"],
                        r["schedule"],
                        int(r["rotation"]),
                    ) == (seed, p, c, a, rot)
                    assert r["q"] == ("" if j is None else str(j / 10))
                    slots = np.array([(x + rot) % 8 for x in phase], dtype=np.int64)
                    validate_queue(r, slots)
                    cnt += 1
                    assert int(r["area"]) / 1920 == float(r["loss"])
                    if stage == "training" and j in (3, 10):
                        original = earlier.pop((seed, p, c, j, rot))
                        assert all(
                            r[k] == v for k, v in original.items() if k not in ("schedule", "q")
                        )
                    if c == "ideal":
                        sim = dict(
                            zip(
                                names, reserve(pos.copy(), tasks, slots, False, 48), strict=True
                            )
                        )
                        for field in (
                            "loss",
                            "distance",
                            "completion",
                            "duplicate_time",
                            "changes",
                        ):
                            assert abs(float(r[field]) - sim[field]) < 1e-8
                        alt += 1
                    item = a if choices is not None else j
                    data[seed, p, c, item].append(
                        [int(r["area"]), *[float(r[x]) for x in FIELDS]]
                    )
    assert next(runs, None) is None and next(launches, None) is None and not earlier
    print(stage, cnt, "queue checks and", alt, "independent ideal checks", flush=True)
    return {k: np.sum(v, axis=0) for k, v in data.items()}


def calibration(d, training):
    grid = rows(d / "grid.csv")
    selected = rows(d / "selection.csv")
    choices = {}
    by_channel = {}
    for p, c in SETTINGS:
        values = np.array(
            [[training[s, p, c, j] for j in range(11)] for s in range(160000, 160160)]
        )
        totals = values.sum(axis=0)
        best = min(range(11), key=lambda k: (totals[k, 0], k))
        choices[p, c] = best
        if p == "translated":
            by_channel[c] = values[:, :, 0]
        for j in range(11):
            r = next(grid)
            assert (r["placement"], r["channel"], float(r["q"])) == (p, c, j / 10)
            assert int(r["area"]) == totals[j, 0] and r["selected"] == str(j == best)
            np.testing.assert_allclose(
                [float(r[x]) for x in ("loss", "distance")], totals[j, 1:3] / 1280, rtol=1e-12
            )
        r = next(selected)
        assert list(r.values()) == [p, c, str(best / 10), str(best == 10), str(best == 0)]
    assert next(grid, None) is None and next(selected, None) is None
    gate = defaultdict(int)
    for r in rows(ROOT / "location_check/data/evaluation.csv.gz"):
        if r["placement"] == "translated" and r["schedule"] == "gate":
            gate[int(r["seed"]) - 160000, r["channel"]] += int(r["area"])
    assert len(gate) == 320
    for ch, r in zip(("ideal", "fifo"), rows(d / "diagnostic.csv"), strict=True):
        halves = [np.argmin(by_channel[ch][i : i + 80].sum(axis=0)) for i in (0, 80)]
        diffs = [gate[i, ch] - by_channel[ch][i, halves[int(i < 80)]] for i in range(160)]
        assert r["channel"] == ch
        assert list(r.values())[1:3] == [str(k / 10) for k in halves]
        assert abs(float(r["gate_minus_crossfit_pp"]) - sum(diffs) / (160 * 8 * 19.2)) < 1e-12
    print(
        "Verified all 44 grid entries, four choices, 10240 earlier records and two split checks"
    )
    return choices


def inference(d, data):
    got = set()
    for r in rows(d / "means.csv"):
        key = int(r["seed"]), r["placement"], r["channel"], r["schedule"]
        assert key not in got
        got.add(key)
        np.testing.assert_allclose([float(r[x]) for x in FIELDS], data[key][1:] / 8, rtol=1e-12)
    assert got == set(data)
    indices = np.random.default_rng(170160).integers(0, 160, (10000, 160))
    counts = np.zeros((10000, 160))
    np.add.at(counts, (np.arange(10000)[:, None], indices), 1.0)
    pairs = [(a, "absolute") for a in ARMS] + [
        ("gate", "even"),
        ("gate", "fixed"),
        ("gate", "refit"),
        ("refit", "even"),
        ("refit", "fixed"),
    ]
    expected = {(p, c, a, b, m) for p, c in SETTINGS for a, b in pairs for m in FIELDS}
    for r in rows(d / "summary.csv"):
        p, c, a, b, m = (r[k] for k in KEYS)
        expected.remove((p, c, a, b, m))

        def value(seed, arm):
            if arm == "absolute":
                return 0.0
            return data[seed, p, c, arm][1 + FIELDS.index(m)] / 8

        vals = np.array([value(s, a) - value(s, b) for s in range(170000, 170160)])
        lo, hi = np.percentile((counts @ vals) / 160, [2.5, 97.5])
        np.testing.assert_allclose(
            [float(r[x]) for x in ("mean", "lower", "upper")],
            [vals.mean(), lo, hi],
            rtol=1e-12,
            atol=1e-11,
        )
    assert not expected
    print("Verified 2560 fresh seed means and 180 estimates with intervals")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data"
    hashes(d)
    audit_runs(d, "pilot", range(169998, 170000))
    training = audit_runs(d, "training", range(160000, 160160))
    selection = calibration(d, training)
    inference(d, audit_runs(d, "evaluation", range(170000, 170160), selection))

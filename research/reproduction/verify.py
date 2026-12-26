from pathlib import Path
import numpy as np, csv, gzip, json, hashlib
from scipy import stats
from collections import defaultdict

out = Path("results")
for fp, group in [
    ("configs/frozen.json", "sha256"),
    ("configs/ties_hash.json", None),
    ("followup_hash.json", "configs_followup.md"),
    ("configs_followup_code.json", "experiments/follow.py"),
]:
    d = json.loads(Path(fp).read_text())
    if group == "sha256":
        d = d[group]
    elif group:
        d = {group: d["Hash"].lower()}
    for path, val in d.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == val
print("4 hash lists OK")


def read(key, n, st, other=1):
    fn = key + ".csv.gz"
    obj = defaultdict(lambda: np.full((n, 8, 2, 3), np.nan))
    with (
        gzip.open(Path("replay") / fn, "rt", newline="") as f,
        gzip.open(out / "raw" / fn, "rt", newline="") as g,
    ):
        N = 0
        for row, prior in zip(csv.DictReader(f), csv.DictReader(g), strict=True):
            row.pop("cpu_ms", None)
            prior.pop("cpu_ms", None)
            assert row == prior, (key, N)
            i = int(row["seed"]) - st
            r = int(row["rotation"])
            j = ["sync", "even"].index(row["schedule"])
            assert 0 <= i < n and 0 <= r < 8
            if key == "follow":
                cond = row["choice"], float(row["spread"])
            elif key == "ties":
                cond = row["rule"], row["layout"]
            else:
                cond = row["layout"]
                assert float(row["served"]) == 60 and float(row["delivered"]) == 540
            assert float(row["offered"]) == (60 if st == 10000 else 120)
            z = obj[cond]
            assert np.isnan(z[i, r, j, 0])
            z[i, r, j] = [float(row[c]) for c in ("loss", "distance", "completion")]
            N += 1
    assert len(obj) == other and N == other * n * 16
    print(key, N, "exact matches")
    return obj


def boot(seed, n):
    return np.random.default_rng(seed).multinomial(n, [1 / n] * n, 10000)


def estimate(B, x, scale=100):
    n = len(x)
    b = B @ x / n
    return np.array([x.mean(), *np.percentile(b, (2.5, 97.5))]) * scale


def gaps(z):
    return (z[:, :, 0] - z[:, :, 1]).mean(axis=1)


def verify(trip, file, keys, cols=("mean", "low", "high"), factor=100):
    f = out / "processed" / (file + ".csv")
    with f.open(newline="") as g:
        (row,) = [r for r in csv.DictReader(g) if all(r[k] == v for k, v in keys.items())]
    ref = np.array([float(row[c]) for c in cols]) * factor
    np.testing.assert_allclose(trip, ref, rtol=0, atol=1e-10)


B = boot(2727, 320)
m = {}
for lay in ("depot", "uniform"):
    cell = f"1_{lay}_auction"
    raw = read("main/" + cell, 320, 10000)[lay]
    x = gaps(raw)[:, 0]
    m[lay] = x
    trip = estimate(B, x)
    verify(trip, "paired", dict(cell=cell, left="sync", right="even", metric="loss"))
    print(
        lay,
        trip,
        "positives",
        sum(x > 1e-12),
        "means",
        100 * raw[:, :, :, 0].mean(axis=(0, 1)),
        "t/p",
        stats.ttest_1samp(x, 0),
        "relative",
        100 * x.mean() / raw[:, :, 1, 0].mean(),
    )
    print("rotation gaps", 100 * (raw[:, :, 0, 0] - raw[:, :, 1, 0]).mean(axis=0))
for test, x in [("H1", m["depot"]), ("H2", m["depot"] - m["uniform"])]:
    trip = estimate(B, x)
    print(test, trip)
    verify(trip, "hypotheses", dict(test=test))
B = boot(9635, 240)
follow = read("follow", 240, 60000, 10)
for key in sorted(follow):
    z = follow[key]
    diff = gaps(z)
    x, y = diff[:, 0], diff[:, 1]
    trip = estimate(B, x)
    verify(
        trip,
        "follow",
        dict(choice=key[0], spread=str(key[1]), metric="loss"),
        ("diff", "low", "high"),
    )
    print(
        key,
        trip,
        "travel",
        estimate(B, y, 1),
        "positive/negative",
        sum(x > 1e-12),
        sum(x < -1e-12),
    )
    if key[0] == "anchor" and key[1] in (0.12, 1.0):
        print(
            stats.ttest_1samp(x, 0),
            "shorter/longer",
            sum((y > 1e-12) & (x < -1e-12)),
            "saved",
            sum(y > 1e-12),
        )
        a = z[:, :, 0] - z[:, :, 1]
        q = (a[:, :, 0] < -1e-12) & (a[:, :, 1] > 1e-12)
        print("both,all", q.sum(), sum(q.all(axis=1)))
B = boot(8117, 240)
ties = read("ties", 240, 80000, 6)
for lay in ("depot", "uniform"):
    ref = gaps(ties["id", lay])[:, 0]
    for rule in ("id", "initial", "every"):
        x = gaps(ties[rule, lay])[:, 0]
        trip, change = estimate(B, x), estimate(B, x - ref)
        verify(trip, "ties", dict(layout=lay, rule=rule, metric="loss"), ("gap", "low", "high"))
        verify(
            change,
            "ties",
            dict(layout=lay, rule=rule, metric="loss"),
            ("change", "change_low", "change_high"),
        )
        print(lay, rule, trip, "change", change)
print("passed")

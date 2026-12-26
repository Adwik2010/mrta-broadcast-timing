from pathlib import Path
from itertools import product
import csv, json, gzip, hashlib
import numpy as np
from scipy.stats import t, binomtest


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


frozen = json.loads(Path("configs/frozen.json").read_text())["sha256"]
assert all(sha(k) == v for k, v in frozen.items())
for fn, hashfn in [
    ("configs_followup.md", "followup_hash.json"),
    ("experiments/follow.py", "configs_followup_code.json"),
]:
    assert sha(fn) == json.loads(Path(hashfn).read_text())["Hash"].lower()
print("Freeze hashes pass")
archive = Path("results/raw")
main = Path("replay/main")
specs = json.loads(Path("configs/main.json").read_text())
total = 0


def rows(p):
    with gzip.open(p, "rb") as f:
        assert next(f).rstrip().endswith(b",cpu_ms")
        return [s.rsplit(b",", 1)[0] for s in f]


for s in specs:
    p = main / (s["cell"] + ".csv.gz")
    q = archive / "main" / p.name
    a = rows(p)
    assert len(a) == s["reps"] * len(s["schedules"]) * s["case"]["period"]
    assert a == rows(q), s["cell"]
    for fn in (p, q):
        meta = json.loads(fn.with_suffix(".json").read_text())
        assert meta["revision"] == frozen and meta["sha256"] == sha(fn)
    total += len(a)
print("Exact scientific matches", total, len(specs))
follow = Path("replay/follow.csv.gz")
assert gzip.decompress(follow.read_bytes()) == gzip.decompress(
    (archive / follow.name).read_bytes()
)
print("Follow-up exact match", len(gzip.decompress(follow.read_bytes()).splitlines()) - 1)


def read(p):
    with gzip.open(p, "rt") as f:
        return list(csv.DictReader(f))


def paired(rows, col="loss", a="sync", b="even", den=960):
    sample = {
        (int(row["seed"]), row["schedule"], int(row["rotation"])): float(row[col])
        for row in rows
    }
    assert len(sample) == len(rows)
    keys = sorted(set(seed for seed, _, _ in sample))

    def vals(s):
        return np.array([[sample[i, s, r] for r in range(8)] for i in keys])

    x, y = vals(a), vals(b)
    if col == "loss":
        for arr in (x, y):
            assert np.max(abs(np.rint(den * arr) - arr * den)) < 1e-8
        x, y = (np.rint(u * den).astype(int) for u in (x, y))
        return (x - y).sum(1) / (8 * den), x.sum(1) / (8 * den), y.sum(1) / (8 * den)
    return (x - y).mean(1), x.mean(1), y.mean(1)


def maincell(s):
    return read(main / (s + ".csv.gz"))


def boot(rng, n):
    return rng.multinomial(n, [1 / n] * n, size=10000)


def ci(weights, arr):
    return np.quantile(weights @ arr / len(arr), [0.025, 0.975])


def describe(lab, d, w):
    n = len(d)
    sd = d.std(ddof=1)
    tval = d.mean() * n**0.5 / sd
    p = 2 * t.sf(abs(tval), n - 1)
    print(
        lab,
        "pp",
        100 * d.mean(),
        100 * ci(w, d),
        "t",
        tval,
        "dz",
        d.mean() / sd,
        "p",
        p,
        "signs",
        sum(d > 1e-12),
        sum(d < -1e-12),
        sum(abs(d) <= 1e-12),
    )
    return p


def holm(p):
    ix = np.argsort(p)
    return np.maximum.accumulate(np.asarray(p)[ix] * np.arange(len(p), 0, -1))[np.argsort(ix)]


A = maincell("1_depot_auction")
d, x, y = paired(A)
u = paired(maincell("1_uniform_auction"))[0]
m, _, me = paired(maincell("1_depot_moving"))
e = paired(maincell("1_depot_eta"))[-1]
v = paired(maincell("4_buffer10_auction"), a="adaptive")[0]
rng = np.random.default_rng(2727)
w = boot(rng, 320)
for n in [80, 64, 112]:
    w4 = boot(rng, n)
ps = [
    describe("H" + str(i), z, w if i < 5 else w4)
    for i, z in enumerate([d, d - u, d - m, me - e, v], 1)
]
print("Holm", holm(ps))
print(
    "sync/even, ticks, relative %",
    x.mean(),
    y.mean(),
    48 * d.mean(),
    100 * d.mean() / y.mean(),
    np.quantile(100 * (w @ d) / (w @ y), [0.025, 0.975]),
)
print("LOO %", 100 * (d.sum() - np.asarray([d.max(), d.min()])) / (len(d) - 1))
print(
    "sign test",
    binomtest(int(sum(d > 0)), len(d)).pvalue,
    "student CI",
    100
    * np.array(t.interval(0.95, len(d) - 1, loc=d.mean(), scale=d.std(ddof=1) / len(d) ** 0.5)),
)
print(
    "Independent draws 20k pp",
    100
    * np.quantile(np.random.default_rng(71).choice(d, (20000, len(d))).mean(1), [0.025, 0.975]),
)
for key in [
    "completion",
    "success",
    "restricted_time",
    "duplicate_time",
    "distance",
    "changes",
    "loser_ticks",
    "age",
    "peak_age",
    "delay",
    "offered",
    "served",
    "delivered",
    "useful_time_copies",
]:
    g, l, r = paired(A, key)
    print(key, l.mean(), r.mean(), g.mean(), ci(w, g))
describe("uniform", u, w)
F = read(follow)
wf = boot(np.random.default_rng(9635), 240)
ps = []
for rule in ["anchor", "current"]:
    for spread in [0.12, 1.0]:
        subset = [row for row in F if row["choice"] == rule and float(row["spread"]) == spread]
        z, l, r = paired(subset, den=1920)
        p = describe(f"{rule} {spread}", z, wf)
        if rule == "anchor":
            ps.append(p)
        for k in ["distance", "repeat", "duplicate_time", "completion"]:
            g, l, r = paired(subset, k)
            print(k, l.mean(), r.mean(), g.mean(), ci(wf, g), sum(g > 0))
print("Holm", holm(ps))
for cell in [
    "2_uniform20_reserve",
    "2_uniform50_reserve",
    "5_gate_depot_both_auction",
    "5_bid_depot_blind",
]:
    if (main / (cell + ".csv.gz")).exists():
        z, *_ = paired(
            maincell(cell), den=(1920 if "20" in cell else 4800 if "50" in cell else 960)
        )
        print(cell, z.mean() * 100, z.min(), z.max())

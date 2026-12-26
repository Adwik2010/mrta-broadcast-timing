import csv, gzip
from pathlib import Path
from fractions import Fraction as Q

root = Path(__file__).resolve().parents[1]

C = {"201403": 1, "031032": 1, "171640": 1}
D = {
    "142426": 6,
    "233106": 1,
    "052625": 10,
    "231647": 1,
    "212325": 1,
    "022723": 9,
    "443436": 1,
    "337357": 1,
    "237214": 2,
    "211334": 1,
    "073723": 1,
    "041425": 4,
    "352643": 1,
}
F = {}
for p in sorted((root / "boundary/robust_data").glob("r*.csv.gz")):
    with gzip.open(p, "rt") as f:
        for r in csv.DictReader(f):
            if r["start"] not in (C | D):
                break
            axis = r["xfirst"]
            key = (r["rule"], axis, r["order"], r["start"], r["phases"])
            assert key not in F
            F[key] = sum(int(r[t]) for t in ("T0", "T1", "T2"))
assert len(F) == 16 * 27 * 24


def gain(rule, order, s, t):
    return F[rule, "1", order, s, t[0] * 3] - F[rule, "1", order, s, t]


for triples in [("010", "101"), ("010", "101", "222")]:
    assert all(sorted(z) == sorted(t[0] for t in triples) for z in zip(*triples))
    q = Q(sum(len(set(t)) > 1 for t in triples), len(triples))
    print("Absolute schedules", triples, "unequal probability", q)
    for name, weights, target in [("C", C, q / 3), ("D", D, -q / 39)]:
        totals = [
            sum(w * gain("CBAA", "012", s, t) for s, w in weights.items()) for t in triples
        ]
        mean = Q(sum(totals), len(triples) * sum(weights.values()))
        print(name, "weighted totals", totals, "mean", mean)
        assert mean == target


k = [("102", "000"), ("102", "112"), ("120", "221")]
assert all(sorted(z) == list("012") for z in zip(*(t for _, t in k)))
v = [sum(gain("ACBBA", order, i, t) for i in C) for order, t in k]
print("Only pooled marginals equal", v, "mean on C", Q(sum(v), 9))
assert v == [0, 1, -2]

ts = ["012", "101", "220"]
assert all(sorted(z) == list("012") for z in zip(*ts))
z = [sum(gain("ACBBA", "102", i, t) for t in ts) for i in D]
original = Q(sum(n * d for n, d in zip(D.values(), z)), 117)
uniform = Q(sum(z), 39)
print("D versus uniform on same support", z, original, uniform)
assert (original, uniform) == (Q(-8, 39), Q(17, 39))


from itertools import product, permutations

ts = ["220", "102", "011"]
assert all(sorted(z) == list("012") for z in zip(*ts))
raw = []
for alg, axis, order in product(("CBAA", "ACBBA"), "01", permutations("012")):
    h = (alg, axis, "".join(order))
    vals = [
        sum(F[h + (start, r * 3)] for r in "012") - 3 * F[h + (start, t)]
        for start, t in zip(C, ts)
    ]
    raw.append(sum(vals))
print("Only uniform over starts", Q(min(raw), 9))
assert min(raw) == 12 and len(raw) == 24

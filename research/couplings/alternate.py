from itertools import permutations, product
from pathlib import Path
import csv
import gzip
import sys

if not __debug__:
    raise ValueError("Run with assertions enabled.")
DATA = Path(sys.argv[1]) / "boundary" / "robust_data"
A = {77: 1, 105: 1, 152: 1}
B = {32: 1, 44: 3, 67: 5, 70: 1, 116: 2, 148: 4, 178: 1, 180: 3, 196: 1, 218: 1}
assert sum(A.values()) == 3 and sum(B.values()) == 22

orders = tuple(map("".join, permutations("012")))
protocols = tuple(product(("ACBBA", "CBAA"), "01", orders))
slots = tuple(map("".join, product("012", repeat=3)))
pa = [
    (27, 24, 12, -3),
    (27, 24, 15, 0),
    (6, 3, 21, 21),
    (18, 24, 12, 3),
    (30, 24, 6, 0),
    (21, 18, 15, 6),
    (27, 27, -9, -15),
    (27, 27, -9, -15),
    (18, 30, 3, -9),
    (-6, -18, 27, 42),
    (3, -9, 24, 39),
    (18, 9, 9, 12),
] + [(6, 12, 3, 6)] * 12
pb = (
    [
        (-2, 2, -17, -8),
        (-44, -40, 46, 20),
        (-9, -26, 6, 6),
        (-4, -4, -13, -10),
        (-5, -12, -15, -1),
        (-3, -4, 12, -7),
        (8, 3, 0, 2),
        (5, 0, 0, 2),
        (22, -1, 4, -5),
        (10, 5, 7, -1),
        (12, -1, -1, -11),
        (1, -6, 3, -6),
    ]
    + [(-34, -32, -1, -2)] * 6
    + [(-10, -15, -3, -4)] * 6
)
assert len(pa) == len(pb) == len(protocols) == 24
F = {}
original = (38, 145, 16, 44, 82, 196)
for label in sorted(set(A) | set(B) | set(original)):
    starts = set()
    with gzip.open(DATA / f"r{label:03d}.csv.gz", "rt", newline="") as f:
        for e in csv.DictReader(f):
            assert int(e["id"]) == label
            starts.add(e["start"])
            k = e["rule"], e["xfirst"], e["order"]
            x = e["phases"]
            assert k in protocols and x in slots and (label, k, x) not in F
            times = [int(e[h]) for h in ("T0", "T1", "T2")]
            assert 0 < min(times) <= max(times) <= 25
            assert int(e["tx"]) == 24 and int(e["rx"]) == 48
            F[label, k, x] = sum(times)
    assert len(starts) == 1
    print(label, starts.pop())
    assert all((label, k, x) in F for k in protocols for x in slots)


def balance(x):
    return [int(x[0] == z) - int(x[j] == z) for j in (1, 2) for z in "12"]


def check(group, potentials, sign, target):
    lowest = []
    for k, coef in zip(protocols, potentials, strict=True):
        for x in slots:
            d = sum(w * (F[i, k, x[0] * 3] - F[i, k, x]) for i, w in group.items())
            lhs = 3 * sign * d - sum(v * t for v, t in zip(coef, balance(x), strict=True))
            if len(set(x)) == 1:
                assert lhs == 0
            else:
                assert lhs >= target, (group, k, x, lhs)
                lowest.append(lhs)
    assert len(lowest) == 576
    print("Minimum", min(lowest), "over", len(lowest), "nontrivial inequalities.")
    print("Expected signed saving at least q times", target, "/", 3 * sum(group.values()))


check(A, pa, 1, 3)
check(B, pb, -1, 1)


def example(k, alternatives):
    assert all(sorted(x[j] for x in alternatives) == list("012") for j in range(3))
    return [sum(F[i, k, x[0] * 3] - F[i, k, x] for x in alternatives) for i in original]


assert example(("CBAA", "1", "012"), ("000", "122", "211")) == [2, 2, 0, 0, 0, 0]
assert example(("ACBBA", "1", "120"), ("000", "112", "221")) == [-7, 0, -1, -1, 0, 0]
print("Both outside-rotation counterexamples checked.")

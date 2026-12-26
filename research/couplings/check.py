from pathlib import Path
from itertools import permutations, product
import csv, gzip, argparse

HERE = Path(__file__).resolve().parent
GRID = HERE.parent / "boundary" / "robust_data"
R = range(3)
SLOTS = tuple(product(R, repeat=3))
PROTOCOLS = tuple(
    product(("CBAA", "ACBBA"), (1, 0), ("012", "021", "102", "120", "201", "210"))
)
A = (38, 145)
B = (16, 44, 82, 196)
C = {38: 1, 145: 1, 152: 1}
D = {
    16: 6,
    40: 1,
    44: 10,
    67: 1,
    72: 1,
    82: 9,
    83: 1,
    98: 1,
    106: 2,
    177: 1,
    180: 1,
    196: 4,
    244: 1,
}
GROUPS = {"C": C, "D": D}
FIRST = PROTOCOLS[0]
assert __debug__


def load(labels):
    starts, F = {}, {}
    for i in labels:
        with gzip.open(GRID / f"r{i:03}.csv.gz", "rt") as f:
            for row in csv.DictReader(f):
                code = row["start"]
                launch = tuple(zip(map(int, code[::2]), map(int, code[1::2])))
                assert i == int(row["id"]) and starts.setdefault(i, launch) == launch
                assert row["tx"] == "24" and row["rx"] == "48"
                h = (row["rule"], int(row["xfirst"]), row["order"])
                x = tuple(map(int, row["phases"]))
                visits = tuple(int(row[f"T{j}"]) for j in R)
                assert h in PROTOCOLS and x in SLOTS and (i, h, x) not in F
                assert 0 < min(visits) <= max(visits) <= 25
                F[i, h, x] = sum(visits)
    assert len(F) == len(starts) * 648
    return starts, F


def slacks(F, g, h):
    w = GROUPS[g]
    sign = 1 if g == "C" else -1
    for x in SLOTS:
        a, b, c = x
        gross = sign * sum(n * (F[i, h, (a, a, a)] - F[i, h, x]) for i, n in w.items())
        coeff = [int(t == l) - int(a == l) for t in (b, c) for l in (1, 2)]
        yield x, gross, coeff


def check(path):
    S, F = load([*C, *D])
    assert len(S) == 16 and sum(D.values()) == 39
    with path.open() as f:
        rows = list(csv.DictReader(f))
    cert = {
        (r["group"], (r["rule"], int(r["xfirst"]), r["order"])): [
            int(r[t]) for t in ["U1", "U2", "V1", "V2"]
        ]
        for r in rows
    }
    assert len(rows) == len(cert) == 48
    for g, h in product(GROUPS, PROTOCOLS):
        u1, u2, v1, v2 = cert[g, h]
        U, V = [0, u1, u2], [0, v1, v2]
        for x, total, _ in slacks(F, g, h):
            a, b, c = x
            assert total >= int(len(set(x)) > 1) + U[b] - U[a] + V[c] - V[a], (h, g, x)
    print(
        "Verified 48 x 27 integer inequalities with",
        len(F),
        "original missions, C and D weights 3 and 39.",
    )

    absolute = ((0, 0, 0), (1, 2, 2), (2, 1, 1))
    assert all(sorted(z) == list(R) for z in zip(*absolute))
    for i in A + B:
        ref = [F[i, FIRST, (r, r, r)] for r in R]
        alt = [F[i, FIRST, x] for x in absolute]
        if i in A:
            assert ref == [18, 20, 22] and alt == [18, 20, 20]
        else:
            assert sum(ref) == sum(alt)
        print("counterexample", i, ref, alt)

    for a, b, c in SLOTS:
        assert F[38, FIRST, (a, b, c)] == 18 + 2 * min(a, c)
        assert F[145, FIRST, (a, b, c)] == 18 + 2 * min(a, b)
        assert F[152, FIRST, (a, b, c)] == 18
    for i, s in S.items():
        assert sum(y == 0 for x, y in s) == int(i in C)

    def gain(i, h, r):
        slots = tuple((r + int(y == 0)) % 3 for _, y in S[i])
        return F[i, h, (r, r, r)] - F[i, h, slots]

    for g, weights in [("A", dict.fromkeys(A, 1)), ("B", dict.fromkeys(B, 1)), *GROUPS.items()]:
        per = [
            [sum(n * gain(i, h, r) for i, n in weights.items()) for r in R] for h in PROTOCOLS
        ]
        worst = min(map(sum, per))
        if g in ("A", "C"):
            assert worst == 8
        else:
            assert all(t == 0 for x in per for t in x)
        if g == "A":
            assert [min(v) for v in zip(*per)] == [0, 0, 8] and max(v[0] for v in per) == 0
        print(g, "minimum sum", worst, "denominator", sum(weights.values()) * 3)

    print("Upper envelopes verified at all 27 triples for each gain layout.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path, nargs="?", default=HERE / "potentials.csv")
    check(p.parse_args().file)

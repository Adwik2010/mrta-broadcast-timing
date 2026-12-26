from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
from math import gcd
from pathlib import Path
from check import C, D, load, SLOTS, PROTOCOLS

if not __debug__:
    raise RuntimeError("Checks require assertions")
HERE = Path(__file__).resolve().parent
T = tuple(t for t in SLOTS if len(set(t)) > 1)
M = tuple(tuple(int(k == l) - int(a == l) for k in (b, c) for l in (1, 2)) for a, b, c in T)
assert len(T) == len(M) == 24


def determinant(rows):
    if len(rows) == 1:
        return rows[0][0]
    return sum(
        (-1) ** j * c * determinant([r[:j] + r[j + 1 :] for r in rows[1:]])
        for j, c in enumerate(rows[0])
        if c
    )


def vertices():

    det = {js: determinant([M[j] for j in js]) for js in combinations(range(24), 4)}
    out = set()
    for js in combinations(range(24), 5):
        co = [(-1) ** j * det[js[:j] + js[j + 1 :]] for j in range(5)]
        if not sum(co):
            continue
        if sum(co) < 0:
            co = [-n for n in co]
        if min(co) < 0:
            continue
        v = [0] * 24
        denom = gcd(*co)
        for j, n in zip(js, co):
            v[j] = n // denom
        assert all(sum(n * k for n, k in zip(v, col)) == 0 for col in zip(*M))
        out.add(tuple(v))
    return sorted(out)


CERT = {
    1: (
        306105468,
        {
            27: 21121842,
            38: 72415482,
            77: 83242452,
            93: 752418,
            108: 69810282,
            119: 15087030,
            129: 10776450,
            145: 67597419,
            206: 72250212,
            246: 80637252,
        },
        {
            1: 30077100,
            3: 33398909,
            235: 30520980,
            2767: 7957179,
            2768: 6338325,
            2894: 71933962,
            6172: 6648570,
            7177: 12369678,
            9287: 841158,
            9288: 17160426,
            9519: 1186560,
        },
    ),
    -1: (
        455040,
        {
            2: 467520,
            16: 1251360,
            30: 520928,
            33: 156000,
            40: 341088,
            44: 1956672,
            67: 725970,
            72: 455040,
            83: 227520,
            106: 61416,
            116: 1160352,
            129: 182016,
            150: 113760,
            193: 753184,
            196: 1365120,
        },
        {
            2: 796320,
            3: 466920,
            264: 271080,
            847: 734265,
            1206: 131400,
            2534: 1299168,
            2535: 227520,
            2796: 386280,
            2830: 227520,
            6172: 25560,
            6477: 11880,
            6566: 64440,
            7045: 46890,
            7467: 7110,
            7889: 41040,
        },
    ),
}


def population_checks(F, V):
    equal = dict.fromkeys(map(int, (HERE / "equal_ids.txt").read_text().split()), 1)
    assert len(equal) == 36 and len(set(equal) & set(D)) == 7 and not set(equal) & set(C)
    groups = [(C, 1, 24), (D, -1, 260), (equal, -1, 936)]
    minima = [None] * 3
    cap = {sgn: [0] * 256 for sgn in CERT}
    L = range(256)
    equal_means = []
    rotation_sums = []
    lone = [(0, 0, 1), (0, 1, 0), (1, 0, 0)]
    for protocol, h in enumerate(PROTOCOLS):
        raw = [[F[i, h, (a,) * 3] - F[i, h, (a, b, c)] for i in L] for a, b, c in T]
        sums = [sum(r) for r in raw]
        rotation_sums.append(
            [
                sum(sums[T.index(tuple((k + r) % 3 for k in slots))] for r in range(3))
                for slots in lone
            ]
        )
        for j, v in enumerate(V):
            k = len(V) * protocol + j
            m = sum(v)
            active = [(n, r) for n, r in zip(v, raw) if n]
            gains = [sum(n * r[i] for n, r in active) for i in L]
            equal_means.append(Q(sum(gains), m * 256))
            for g, (p, sgn, denom) in enumerate(groups):
                z = sgn * sum(w * gains[i] for i, w in p.items())
                largest = max(sgn * gains[i] for i in p)
                smallest = min(gains) if sgn == 1 else -max(gains)
                assert z > 0
                assert denom * z >= sum(p.values()) * (largest - smallest)
                margin = Q(z, m * sum(p.values()))
                if minima[g] is None or minima[g] > margin:
                    minima[g] = margin
            for sign, (U, x, y) in CERT.items():
                assert sign * sum(t * gains[i] for i, t in x.items()) >= m * U
                if k in y:
                    for i, gain in enumerate(gains):
                        cap[sign][i] += sign * y[k] * gain
    assert (min(equal_means), max(equal_means)) == (Q(-39, 256), Q(1055, 1536))
    assert len(equal_means) == 10128 and sum(x < 0 for x in equal_means) == 73
    assert sum(x > 0 for x in equal_means) == 10055
    print("Equal-weight range over all 256 starts at q=1", min(equal_means), max(equal_means))
    print("Order-specific sums for 001,010,100 before division by 768")
    for h, r in zip(PROTOCOLS, rotation_sums, strict=True):
        print(*h, *r)
    assert PROTOCOLS[-1] == ("ACBBA", 0, "210") and rotation_sums[-1] == [-98, 134, 61]
    assert sum(a < 0 < b for a, b, _ in rotation_sums) == 3
    assert all(sum(col) > 0 for k in range(0, 24, 6) for col in zip(*rotation_sums[k : k + 6]))
    assert minima == [Q(1, 3), Q(1, 39), Q(1, 108)]
    print("Min signed means at q=1 for C, D, equal:", *[str(x) for x in minima])
    for sign, (U, x, y) in CERT.items():
        assert all(w > 0 for w in (*x.values(), *y.values()))
        assert max(y) < len(V) * len(PROTOCOLS)
        K = sum(x.values())
        assert K == sum(t * sum(V[k % len(V)]) for k, t in y.items())
        assert max(cap[sign]) == U
        val = Q(U, K)
        print(
            "Best margin for sign", sign, ":", val, float(val), "starts", len(x), "rows", len(y)
        )

    cases = [
        ("120", ["112", "221"], 152, 38),
        ("102", ["010", "101"], 67, 98),
        ("102", ["122", "212", "221"], 89, 150),
    ]
    for (p, sign, d), (order, ts, i, j) in zip(groups, cases, strict=True):
        h = ("ACBBA", 1, order)
        law = Counter(tuple(map(int, t)) for t in ts)
        assert tuple(law[t] for t in T) in V
        assert i in p and j in p and Q(p[i], sum(p.values())) > Q(1, d)
        z = {
            l: sign * sum(n * (F[l, h, (t[0],) * 3] - F[l, h, t]) for t, n in law.items())
            for l in p
        }
        expected = Q(sum(n * z[l] for l, n in p.items()), sum(p.values()))
        assert expected > 0 and expected == Q(z[i] - z[j], d)
        print("Tie with TV", Q(1, d), "donor", i, "receiver", j, "signed sums", z[i], z[j])

    h = ("ACBBA", 1, "102")
    tests = [
        (D, h, ["010", "101", "222"], -3),
        (equal, ("CBAA", 0, "012"), ["002", "110", "221"], -1),
    ]
    for p, h, ts, total in tests:
        assert all(sorted(t) == list("012") for t in zip(*ts))
        sums = [
            sum(
                n * (F[l, h, (int(t[0]),) * 3] - F[l, h, tuple(map(int, t))])
                for l, n in p.items()
            )
            for t in ts
        ]
        assert sum(sums) == total
        print("Uniform law", ts, "summed savings", sums)
    h = ("ACBBA", 1, "102")
    sums = [
        sum(F[i, h, (t[0],) * 3] - F[i, h, t] for t in [(0, 1, 0), (1, 0, 1), (2, 2, 2)])
        for i in [67, 98]
    ]
    assert sums == [-4, 16]
    print("All checks passed.")


if __name__ == "__main__":
    v = vertices()
    assert len(v) == 422
    print(
        "Extreme laws:",
        len(v),
        "by support:",
        sorted(Counter(sum(n > 0 for n in x) for x in v).items()),
    )
    print("Total law-protocol pairs:", len(v) * len(PROTOCOLS))
    starts, F = load(range(256))
    assert len(set(starts.values())) == len(starts) == 256
    population_checks(F, v)

import argparse, csv, gzip
from pathlib import Path
from itertools import permutations, product
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
assert __debug__
A = (38, 145)
B = (16, 44, 82, 196)
D = range(3)
PERMS = ["".join(map(str, p)) for p in permutations(D)]
OFFS = [f"0{u}{v}" for u, v in product(D, repeat=2)]
PROT = list(product(("CBAA", "ACBBA"), "10", PERMS))


def rel(start):
    bits = [int(y == 0) for _, y in start]
    return "".join(str((b - bits[0]) % 3) for b in bits)


def readcost(path, mode=None):
    cost = {}
    with gzip.open(path, "rt") as f:
        for r in csv.DictReader(f):
            if mode and r["mode"] != mode:
                continue
            cfg = r["rule"], r["xfirst"], r["order"]
            assert cfg in PROT and r["tx"] == "24" and r["rx"] == "48"
            t = tuple(int(r[f"T{i}"]) for i in D)
            assert min(t) > 0
            v = list(map(int, r["phases"]))
            z = "".join(str((i - v[0]) % 3) for i in v)
            assert v[0] not in cost.setdefault((cfg, z), {})
            cost[cfg, z][v[0]] = sum(t)
    assert len(cost) == 216 and all(set(t) == set(D) for t in cost.values())
    return {
        (cfg, o): sum(cost[cfg, "000"].values()) - sum(t.values())
        for (cfg, o), t in cost.items()
    }


def check(raw, out):
    out.mkdir(exist_ok=True, parents=True)
    starts = {}
    with (out / "outside.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "rule", "xfirst", "order", "relative", "D3"])
        outside = Counter()
        for l in range(256):
            p = ROOT / "boundary/robust_data" / f"r{l:03}.csv.gz"
            with gzip.open(p, "rt") as g:
                a = list(map(int, next(csv.DictReader(g))["start"]))
            s = starts[l] = list(zip(a[::2], a[1::2]))
            o = rel(s)
            C = readcost(p)
            if l in A + B:
                assert C == readcost(raw / f"{l:03}_012.csv.gz", "all")
                continue
            for h in PROT:
                gain = C[h, o]
                outside[(gain > 0) - (gain < 0)] += 1
                w.writerow([l, *h, o, gain])
    print("outside 250 x 24", outside)
    assert sum(outside.values()) == 6000
    table = {}
    with (out / "choices.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "mode id relabel rule xfirst order local_relative local_D3 best_D3".split() + OFFS
        )
        for m, l, p in product(("all", "latest", "mask"), A + B, PERMS):
            C = readcost(raw / f"{l:03}_{p}.csv.gz", m)
            s = [starts[l][int(i)] for i in p]
            v = rel(s)
            assert (v == "000") == (l in B)
            for h in PROT:
                row = [C[h, o] for o in OFFS]
                val = C[h, v]
                table[m, l, p, h] = val, max(row)
                w.writerow([m, l, p, *h, v, val, max(row), *row])
    with (out / "bounds.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "mode labels rule xfirst order local_A best_A denominator_A local_B denominator_B".split()
        )
        for m, labels in product(("all", "latest", "mask"), (("012",), PERMS)):
            worst = []
            upper = []
            for h in PROT:
                local, unrestricted = [
                    sum(table[m, l, p, h][k] for l, p in product(A, labels)) for k in (0, 1)
                ]
                costB = sum(table[m, l, p, h][0] for l, p in product(B, labels))
                assert costB == 0
                worst.append(local)
                upper.append(unrestricted)
                w.writerow(
                    [
                        m,
                        "fixed" if len(labels) == 1 else "uniform",
                        *h,
                        local,
                        unrestricted,
                        6 * len(labels),
                        costB,
                        12 * len(labels),
                    ]
                )
            print(
                m,
                len(labels),
                "minimum, upper bound, denominator",
                min(worst),
                upper[0],
                6 * len(labels),
            )
            if m != "mask":
                assert min(worst) == upper[0] == (8 if len(labels) == 1 else 36)
                assert all(table[m, l, "012", h][0] >= 4 for l, h in product(A, PROT))
                assert all(table[m, l, "012", PROT[0]] == (4, 4) for l in A)
    print("upper-bound convention", PROT[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    check(a.raw, a.out)

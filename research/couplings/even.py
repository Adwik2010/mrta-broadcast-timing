from fractions import Fraction as Q
from pathlib import Path
from itertools import permutations, product
import gzip, csv

base = Path(__file__).resolve().parents[1] / "boundary" / "robust_data"
counts = {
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
orders = ["".join(x) for x in permutations("012")]
other = {"201403": 1, "031032": 1, "171640": 1}


def get_values():
    f = {}
    for path in base.glob("r*.csv.gz"):
        with gzip.open(path, "rt") as fh:
            for row in csv.DictReader(fh):
                if row["start"] not in (counts | other):
                    break
                key = tuple(row[c] for c in ("rule", "xfirst", "order", "start", "phases"))
                assert key not in f
                f[key] = sum(int(row[c]) for c in ("T0", "T1", "T2"))
    assert len(f) == 16 * 24 * 27
    return f


def main():
    f = get_values()
    pairs = []
    for alg in ["CBAA", "ACBBA"]:
        means = []
        for axis, order in product("10", orders):

            def change(start, t):
                key = (alg, axis, order, start)
                return f[key + (t[0] * 3,)] - f[key + (t,)]

            a = [
                Q(
                    sum(w * change(s, t) for t in orders for s, w in p.items()),
                    6 * sum(p.values()),
                )
                for p in (counts, dict.fromkeys(counts, 1))
            ]
            print(alg, axis, order, *map(str, a))
            means.append(a)
            pairs.append((Q(sum(change(s, t) for s in other for t in orders), 18), a[0]))
        col = list(zip(*means))
        avg = tuple(sum(x) / 12 for x in col)
        expected = (Q(-25, 234), Q(1, 12)) if alg == "CBAA" else (Q(-32, 117), Q(-1, 117))
        assert avg == expected
        print(alg, "printed and equal means:", *map(str, avg))
        print(alg, "range for equal:", *map(str, [min(col[1]), max(col[1])]))
    assert min(x for x, y in pairs) == Q(8, 9) and max(y for x, y in pairs) == Q(-10, 117)
    print(
        "Lowest C saving and highest D saving:",
        str(min(x for x, y in pairs)),
        str(max(y for x, y in pairs)),
    )


if __name__ == "__main__":
    main()

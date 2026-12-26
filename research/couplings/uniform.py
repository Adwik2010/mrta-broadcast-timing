from pathlib import Path
import csv
from check import PROTOCOLS, SLOTS, C, load

HERE = Path(__file__).resolve().parent


def audit():
    labels = [int(v) for v in (HERE / "equal_ids.txt").read_text().split()]
    assert len(set(labels)) == len(labels) == 36
    assert not set(labels).intersection(C)
    S, F = load(labels)
    with (HERE / "equal_potentials.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 24
    sums = []
    for h, r in zip(PROTOCOLS, rows):
        assert h == (r["rule"], int(r["xfirst"]), r["order"])
        u = [0, int(r["u1"]), int(r["u2"])]
        v = [0, int(r["v1"]), int(r["v2"])]
        for a, b, c in SLOTS:
            signed = sum(F[i, h, (a, b, c)] - F[i, h, (a, a, a)] for i in labels)
            assert 3 * signed >= int(len({a, b, c}) > 1) + u[b] - u[a] + v[c] - v[a]
        local = sum(
            F[i, h, (j, j, j)] - F[i, h, tuple((j + int(y == 0)) % 3 for _, y in S[i])]
            for i in labels
            for j in range(3)
        )
        sums.append(local)
    print("Verified 36 equal weights and 648 inequalities. Upper bound -q/108.")
    print("Local rule minimum numerator", min(sums), "out of 108")
    assert min(sums) == -4


if __name__ == "__main__":
    audit()

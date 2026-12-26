import csv, json
from pathlib import Path
import argparse
from .run import c, starts, code, MAPS, SLOTS
from .analyze import nearest
from census import analyze as an, game
from itertools import groupby


def matrix(folder, m, a):
    mat = {}
    for name, r in groupby(an.rows_from(folder / (a + m + ".csv.gz")), lambda d: d[1]):
        values = {d[3]: int(d[7]) for d in r if d[2] == "13"}
        assert len(values) == 27
        mat[name] = an.contrasts(values, True)[1:]
    assert len(mat) == 1716
    return mat


def certificates(mat):
    labels = list(mat)
    out = {}
    for sign, nm in [(1, "help"), (-1, "hurt")]:
        a = [[sign * v for v in row] for row in mat.values()]
        r, w, val = game.solve(a)
        den = sum(r.values())
        checks = [sum(k * a[i][j] for i, k in r.items()) for j in range(16)]
        assert min(checks) * val.denominator == den * val.numerator
        out[nm] = dict(
            support={labels[i]: k for i, k in r.items()},
            denominator=den * 3,
            minimum_sum=min(checks),
            signed_sums=checks,
            counterstrategy={str(i): k for i, k in w.items()},
        )
    return out


def main(folder):
    out = {}
    table = []
    for m in MAPS:
        x, y = [matrix(folder, m, a) for a in ("CBAA", "ACBBA")]
        z = {k: x[k] + y[k] for k in x}
        for k, row in z.items():
            table.append([m, k, *row])
        keep = {code(s): z[code(s)] for s in starts(m) if nearest(m, s)}
        out[m] = dict(ordered=certificates(z), unique=certificates(keep))
        print(m, out[m])
    (folder / "joint.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    with (folder / "orbits.csv").open("w", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(
            ["map", "starts"] + [k + "_" + s for k in ("cbaa", "acbba") for s in an.NAMES]
        )
        w.writerows(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder)

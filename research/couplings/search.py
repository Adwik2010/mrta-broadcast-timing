from check import GROUPS, PROTOCOLS, load, slacks, check
from scipy.optimize import Bounds, LinearConstraint, milp
import numpy as np
from pathlib import Path
import argparse, csv


def coefficients(path):
    _, F = load([i for group in GROUPS.values() for i in group])
    with path.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["group", "rule", "xfirst", "order", "U1", "U2", "V1", "V2"])
        for g in GROUPS:
            for h in PROTOCOLS:
                rows = [(x, t, k) for x, t, k in slacks(F, g, h) if len(set(x)) > 1]

                a = np.array(
                    [k + [0] for x, t, k in rows]
                    + [list(v) + [-1] for v in np.vstack((np.eye(4), -np.eye(4)))]
                )
                b = np.array([t - 1 for x, t, k in rows] + [0] * 8)
                r = milp(
                    [0, 0, 0, 0, 1],
                    integrality=np.ones(5),
                    bounds=Bounds(-np.inf, np.inf),
                    constraints=LinearConstraint(a, -np.inf, b),
                )
                assert r.success
                z = np.rint(r.x).astype(int)
                assert np.all(a @ z <= b)
                w.writerow([g, *h, *z[:4]])
    check(path)


def find():

    S, F = load(range(256))
    for g, sgn, mandatory in [("C", 1, [38, 145]), ("D", -1, [16, 44, 82, 196])]:
        allow = [int(sum(y == 0 for x, y in S[i]) == int(g == "C")) for i in range(256)]

        rows = []
        for j, h in enumerate(PROTOCOLS):
            for x, _, v in slacks(F, g, h):
                if len(set(x)) == 1:
                    continue
                gains = [sgn * (F[i, h, (x[0],) * 3] - F[i, h, x]) for i in range(256)]
                p = np.zeros(96, dtype=int)
                p[4 * j : 4 * j + 4] = v
                rows.append([*gains, *(-p)])
        lo = [int(i in mandatory) for i in range(256)] + [-np.inf] * 96
        hi = [10 * a for a in allow] + [np.inf] * 96
        m = np.array(rows)
        sol = milp(
            c=[1] * 256 + [0] * 96,
            integrality=np.ones(352),
            bounds=Bounds(lo, hi),
            constraints=LinearConstraint(m, 1, np.inf),
            options={"time_limit": 60},
        )
        if sol.x is None:
            print("No search witness from this run", g, sol.message)
            continue
        x = np.rint(sol.x).astype(int)
        assert np.all(m @ x >= 1) and np.all(x >= lo) and np.all(x <= hi)
        print(g, "alternative search output", {i: int(v) for i, v in enumerate(x[:256]) if v})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--find", action="store_true")
    a = p.parse_args()
    if a.find:
        find()
    coefficients(a.dest)

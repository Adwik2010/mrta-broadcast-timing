from itertools import product
import numpy as np
import pandas as pd
from analysis.estimate import OUT
from src.model import Case, scenario, kernel


def verify():
    original = pd.read_csv(OUT / "witness.csv.gz")
    base = original.groupby(["P", "offsetB", "offsetC", "shared"]).total.sum()
    seen = []
    for P in range(2, 13):
        R, H = 2 * P + 1, 12 * P
        args = list(scenario(Case(n=3, density=1, period=P, horizon=H)))
        args[1] = np.array([[0.0, 0.0], [2.0 * R + 2, 0.0], [-2.0 * R - 2, 0.0]])
        for u, v in product(range(P), repeat=2):
            total = 0
            for a in range(P):
                b, c = (a + u) % P, (a + v) % P
                args[0][:] = [[-R, 0], [3 * R + 2, 0], [R, 0]]
                args[4][:] = [a, b, c]
                scores, pos, choice, *_ = kernel(*args, P, H, 2, 0, 3, 3, 0, 1, 0.0, True)
                visits = (pos[1:] == args[1][choice]).all(axis=2) & (choice >= 0)
                times = [
                    1 + np.flatnonzero((visits & (choice == j)).any(axis=1))[0]
                    for j in range(3)
                ]
                assert times == [R, R, 3 * R + 2 + 2 * max(0, b - a)], (P, u, v, a, times)
                assert abs(scores[0] * H * 3 - sum(times)) < 1e-8
                total += sum(times)
                seen.append([P, R, u, v, a, *times, sum(times)])
            g = base.loc[P, 0, 0, 1] - base.loc[P, u, v, 1]
            d = base.loc[P, 0, 0, 0] - base.loc[P, u, v, 0]
            swapped = P * (5 * R + 2) - total
            assert g == -swapped == 2 * u * (P - u)
            assert d == -2 * v * (P - v)
            assert (min(g, d, swapped) >= 0) == (u == 0 and v == 0)
    pd.DataFrame(
        seen, columns=["P", "R", "offsetB", "offsetC", "rotation", "X", "Y", "Z", "total"]
    ).to_csv(OUT / "swapped.csv.gz", index=False)
    print(len(seen), "additional checks, all inequalities verified")


if __name__ == "__main__":
    verify()

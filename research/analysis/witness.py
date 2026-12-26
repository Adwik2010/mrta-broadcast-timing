import numpy as np
import pandas as pd
from analysis.estimate import OUT
from src.model import Case, kernel, scenario


def trial(P, L, common, ph, coords=False):
    H = 12 * P
    args = list(scenario(Case(n=3, period=P, horizon=H)))
    args[0][:, 0] = [-L - 2] * 3 if common else [-L, L, 3 * L + 2]
    args[0][:, 1] = 0.0
    args[1] = np.array([[0.0, 0.0], [2.0 * L + 2, 0.0], [-2.0 * L - 2, 0.0]])
    args[4][:] = ph
    a, b, c = ph
    res = kernel(*args, P, H, 2, 0, 3, 3, 0, 1, 0.0, True)
    times = [
        np.where(((res[1][1:, :, 0] == u) & (res[2] == j)).any(axis=1))[0][0] + 1
        for j, u in enumerate(args[1][:, 0])
    ]
    truth = (
        [L + 2 + 2 * (min(a, b) + 1), 3 * L + 4 + 2 * (a + 1), L]
        if common
        else [L, L, 3 * L + 2 + 2 * max(0, c - a)]
    )
    assert times == truth and abs(3 * H * res[0][0] - sum(times)) < 1e-8, (
        P,
        L,
        common,
        ph,
        times,
        truth,
    )
    return res[1][:, :, 0] if coords else times


if __name__ == "__main__":
    records = []
    for P in range(2, 13):
        L = 2 * P + 1
        for b in range(P):
            for c in range(P):
                for common in (True, False):
                    total = 0
                    for r in range(P):
                        ph = (r, (r + b) % P, (r + c) % P)
                        x, y, z = trial(P, L, common, ph)
                        records.append([P, L, int(common), b, c, r, x, y, z, x + y + z])
                        total += x + y + z
                    expected = (
                        P * (5 * L + 6 + 2 * (P + 1)) - 2 * b * (P - b)
                        if common
                        else P * (5 * L + 2) + 2 * c * (P - c)
                    )
                    assert expected == total, (P, b, c, common, total, expected)
    out = pd.DataFrame(
        records,
        columns=["P", "L", "shared", "offsetB", "offsetC", "rotation", "X", "Y", "Z", "total"],
    )
    out.to_csv(OUT / "witness.csv.gz", index=False)
    print(len(out), "exact rotation-specific checks")
    print(
        out[
            (out.P == 6)
            & (
                ((out.offsetB == 0) & (out.offsetC == 0))
                | ((out.offsetB == 2) & (out.offsetC == 4))
            )
        ]
        .groupby(["offsetB", "shared"])
        .total.mean()
    )

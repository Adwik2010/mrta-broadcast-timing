import itertools
import numpy as np
import pandas as pd
from src.model import Case, scenario, kernel
from analysis.estimate import OUT


def examples():
    rows = []
    for name, start, x in [
        ("separate", [-9, 9, 29], [0, 20, -20]),
        ("shared", [0, 0, 0], [9, -11, -15]),
    ]:
        for s in ["sync", "even"]:
            for r in range(4):
                args = list(scenario(Case(n=3, period=4, horizon=36)))
                args[0][:, 0] = start
                args[0][:, 1] = 0.0
                args[1] = np.array([[v, 0.0] for v in x])
                args[4][:] = ((s == "even") * np.array([0, 1, 2]) + r) % 4
                rr = kernel(*args, 4, 36, 2, 0, 3, 3, 0, 1, 0.0, True)
                stamp = []
                for a in range(3):
                    time = (
                        np.where(((rr[1][1:, :, 0] == x[a]) & (rr[2] == a)).any(axis=1))[0][0]
                        + 1
                    )
                    stamp.append(time)
                assert abs(sum(stamp) - 108 * rr[0][0]) < 1e-9
                rows.append([name, s, r, *stamp, sum(stamp), rr[0][0], rr[0][5], rr[0][4]])
    ans = pd.DataFrame(
        rows,
        columns=[
            "layout",
            "schedule",
            "rotation",
            "X",
            "Y",
            "Z",
            "sum",
            "loss",
            "dup",
            "travel",
        ],
    )
    ans.to_csv(OUT / "counterexamples.csv", index=False)
    print(ans.groupby(["layout", "schedule"]).mean())


def identity():
    checked = 0
    for P in range(2, 10):
        for k in range(1, 6):
            for phases in itertools.combinations_with_replacement(range(P), k):
                gaps = np.diff([*phases, phases[0] + P])
                predicted = sum(gaps * (gaps + 1)) // 2
                observed = sum(1 + min((p + r) % P for p in phases) for r in range(P))
                assert predicted == observed
                assert 2 * predicted <= P * (P + 1)
                checked += 1
    return checked


def extras():
    a = pd.read_csv(OUT / "scenario_means.csv.gz")
    rng = np.random.default_rng(2727)
    for st, g in a.groupby("stage"):
        n = g.seed.nunique()
        w = rng.multinomial(n, [1 / n] * n, size=10000) / n

    def delta(tag):
        c = a[a.cell == tag].pivot(index="seed", columns="schedule", values="loss")
        return (c["sync"] - c["even"]).to_numpy()

    y = delta("5_bid_depot_moving") - delta("5_bid_depot_rebid")
    lo, hi = np.quantile(w @ y, [0.025, 0.975])
    common = (
        delta("5_bid_depot_auction")
        - delta("5_gate_depot_sample_auction")
        - delta("5_gate_depot_release_auction")
        + delta("5_gate_depot_both_auction")
    )
    cl, ch = np.quantile(w @ common, [0.025, 0.975])
    out = pd.DataFrame(
        [
            dict(
                identity_checks=identity(),
                refresh=y.mean(),
                refresh_lo=lo,
                refresh_hi=hi,
                gate_interaction=common.mean(),
                gate_lo=cl,
                gate_hi=ch,
            )
        ]
    )
    out.to_csv(OUT / "mechanism.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    examples()
    extras()

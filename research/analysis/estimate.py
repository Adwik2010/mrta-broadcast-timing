from pathlib import Path
import argparse, json, sys
import numpy as np
import pandas as pd
from scipy import stats
from experiments.run import stamp, sha
from src.model import METRICS

OUT = Path("results/processed")


def get_data(folder):
    spec = json.loads(Path("configs/main.json").read_text())
    frozen = json.loads(Path("configs/frozen.json").read_text())["sha256"]
    assert stamp() == frozen
    assert set(p.name for p in folder.glob("*.csv.gz")) == {x["cell"] + ".csv.gz" for x in spec}
    assert not list(folder.glob("*.failure"))
    A = []
    clocks = []
    count = 0
    bystage = {}
    for c in spec:
        cell = c["cell"]
        path = folder / (cell + ".csv.gz")
        meta = json.loads(path.with_suffix(".json").read_text())
        assert meta["sha256"] == sha(path) and meta["revision"] == frozen
        d = pd.read_csv(path)
        k = c["case"]
        n, P, H = k["n"], k["period"], k["horizon"]
        assert len(d) == meta["rows"] == c["reps"] * len(c["schedules"]) * P
        count += len(d)
        bystage[c["stage"]] = bystage.get(c["stage"], 0) + len(d)
        assert set(d.seed) == set(range(c["start"], c["start"] + c["reps"]))
        assert set(d.rotation) == set(range(P)) and set(d.schedule) == set(c["schedules"])
        assert not d.duplicated(["seed", "rotation", "schedule"]).any()
        for name, value in k.items():
            assert d[name].eq(value).all(), (name, value, cell)
        assert d.offered.eq(n * H // P).all() and d.offered_bytes.eq(1024 * d.offered).all()
        assert (d.served + d.overflow + d.late == d.offered).all()
        assert ((n - 1) * d.served == d.delivered + d.erased).all()
        assert (d.delivered * 1024 == d.received_bytes).all()
        assert d.loss.between(0, 1).all() and d.completion.between(0, 1).all()
        assert (d.success == (d.completion == 1)).all()
        assert (
            np.allclose((d.loss * H * n * k["density"]) % 1, 0, atol=1e-8)
            or np.max(
                abs(d.loss * H * n * k["density"] - np.rint(d.loss * H * n * k["density"]))
            )
            < 1e-7
        )
        if k["channel"] == "ideal" and not k["radius"]:
            assert d.groupby("seed").delivered.nunique().max() == 1
            if c["stage"] != 4 and k["gate"] == "live":
                for col in ("age", "peak_age", "useful_time_copies"):
                    a = d.groupby(["seed", "schedule"])[col].mean().unstack()
                    assert np.allclose(a["sync"], a["even"], rtol=0, atol=1e-10), (cell, col)
        if k["policy"] == "blind" or k["gate"] == "both":
            for col in ["loss", "completion", "duplicate_time", "distance", "changes"]:
                assert d.groupby("seed")[col].nunique().max() == 1, (cell, col)
        dd = d.groupby(["seed", "schedule"])[list(METRICS) + ["cpu_ms"]].mean().reset_index()
        dd["stage"] = c["stage"]
        dd["cell"] = cell
        A.append(dd)
        ct = d.groupby(["rotation", "schedule"]).loss.mean().reset_index()
        ct["cell"] = cell
        clocks.append(ct)
    pd.concat(clocks).to_csv(OUT / "rotations.csv", index=False)
    audit = dict(
        runs=count,
        cells=len(spec),
        by_stage=bystage,
        checks="passed rows, seeds, config, support, accounting, ideal delivered counts, fixed phase mean and peak age and pre-deadline copies, gated and blind controls",
    )
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2))
    print(audit)
    return pd.concat(A, ignore_index=True)


def holm(x):
    order = np.argsort(x)
    y = np.empty(len(x))
    y[order] = np.minimum(
        1, np.maximum.accumulate(np.array(x)[order] * np.arange(len(x), 0, -1))
    )
    return y


def main(folder):
    OUT.mkdir(exist_ok=True, parents=True)
    d = get_data(folder)
    d.to_csv(OUT / "scenario_means.csv.gz", index=False)
    rng = np.random.default_rng(2727)
    W = {}
    res = []
    pair = []
    S = {}
    mets = [
        "loss",
        "completion",
        "duplicate_time",
        "distance",
        "loser_ticks",
        "changes",
        "pdr",
        "age",
        "work_fairness",
        "restricted_time",
        "success",
        "stale_time",
        "duplicate_visits",
        "within_frame",
        "switches",
        "useful_time_copies",
    ]
    for st, part in d.groupby("stage"):
        n = part.seed.nunique()
        W[st] = rng.multinomial(n, [1 / n] * n, size=10000) / n
        for cell, T in part.groupby("cell"):
            z = {
                s: g.set_index("seed").sort_index()[list(METRICS) + ["cpu_ms"]]
                for s, g in T.groupby("schedule")
            }
            S[cell] = z
            for s, g in z.items():
                assert len(g) == n and not g[mets].isna().any().any()
                loss = W[st] @ g.loss.to_numpy()
                res.append(
                    dict(
                        cell=cell,
                        schedule=s,
                        nseeds=n,
                        **g.mean().to_dict(),
                        low=np.quantile(loss, 0.025),
                        high=np.quantile(loss, 0.975),
                        median_kernel_ms=g.cpu_ms.median(),
                    )
                )
            for a, b in [("sync", "even")] + (
                [("adaptive", s) for s in z if s != "adaptive"] if st == 4 else []
            ):
                df = z[a][mets] - z[b][mets]
                vals = df.to_numpy()
                means = vals.mean(axis=0)
                boots = W[st] @ vals
                lo, hi = np.quantile(boots, [0.025, 0.975], axis=0)
                for j, name in enumerate(mets):
                    pair.append(
                        dict(
                            cell=cell,
                            left=a,
                            right=b,
                            metric=name,
                            nseeds=n,
                            mean=means[j],
                            low=lo[j],
                            high=hi[j],
                            positive=(vals[:, j] > 1e-12).sum(),
                            tied=(abs(vals[:, j]) <= 1e-12).sum(),
                            negative=(vals[:, j] < -1e-12).sum(),
                        )
                    )
    pd.DataFrame(res).to_csv(OUT / "cells.csv", index=False)
    pd.DataFrame(pair).to_csv(OUT / "paired.csv", index=False)

    def v(c, s):
        return S[c][s].loss

    def D(c):
        return v(c, "sync") - v(c, "even")

    A = "1_depot_auction"
    U = "1_uniform_auction"
    M = "1_depot_moving"
    B = "4_buffer10_auction"
    hypotheses = [
        D(A),
        D(A) - D(U),
        D(A) - D(M),
        v(M, "even") - v("1_depot_eta", "even"),
        v(B, "adaptive") - v(B, "even"),
    ]
    L = []
    for r, y in enumerate(hypotheses):
        n = len(y)
        boot = W[1 if r < 4 else 4] @ y.to_numpy()
        lo, hi = np.quantile(boot, [0.025, 0.975])
        t, p = stats.ttest_1samp(y, 0.0)
        loo = (y.sum() - y) / (n - 1)
        L.append(
            dict(
                test="H" + str(r + 1),
                n=n,
                mean=y.mean(),
                low=lo,
                high=hi,
                sd=y.std(),
                dz=y.mean() / y.std(),
                t=t,
                p=p,
                loo_low=loo.min(),
                loo_high=loo.max(),
                median=y.median(),
                positive=(y > 1e-12).sum(),
                negative=(y < -1e-12).sum(),
                ties=(abs(y) <= 1e-12).sum(),
            )
        )
    h = pd.DataFrame(L)
    h["holm"] = holm(h.p)
    print(h.to_string(index=False))
    h.to_csv(OUT / "hypotheses.csv", index=False)
    rel = []
    for c in [A, U, M, "1_uniform_moving", "1_depot_eta", "1_uniform_eta"]:
        y = D(c)
        ref = v(c, "even")
        lo, hi = np.quantile(
            100 * (W[1] @ y.to_numpy()) / (W[1] @ ref.to_numpy()), [0.025, 0.975]
        )
        rel.append(dict(cell=c, penalty=100 * y.mean() / ref.mean(), low=lo, high=hi))
    pd.DataFrame(rel).to_csv(OUT / "relative.csv", index=False)
    print(pd.DataFrame(rel))

    more = []
    for c in [
        "5_gate_depot_sample_auction",
        "5_gate_depot_release_auction",
        "5_gate_depot_both_auction",
        "5_bid_depot_rebid",
        "5_bid_depot_moving",
        "5_bid_depot_eta",
        "5_bid_uniform_auction",
    ]:
        y = D("5_bid_depot_auction") - D(c)
        lo, hi = np.quantile(W[5] @ y.to_numpy(), [0.025, 0.975])
        more.append(
            dict(reference="5_bid_depot_auction", cell=c, mean=y.mean(), low=lo, high=hi)
        )
    pd.DataFrame(more).to_csv(OUT / "interactions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("results/raw/main"))
    main(parser.parse_args().raw)

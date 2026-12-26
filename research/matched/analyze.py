import argparse, csv, io, gzip, json, hashlib
from collections import Counter
from pathlib import Path
from .run import cases, verify, freeze_paths, sha, ROOT
from .model import ARMS, LAYOUTS, RULES, SLOTS
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp


def load(folder, pilot=False):
    spec = json.loads((folder / "manifest.json").read_text("utf8"))
    assert spec["pilot"] == pilot and spec["seeds"] == cases(pilot)
    assert spec["source"] == {p.relative_to(ROOT).as_posix(): sha(p) for p in freeze_paths()}
    lines = (folder / "completed.txt").read_text("utf8").splitlines()
    hashes = {int(k): h for k, h in map(str.split, lines)}
    assert len(hashes) == len(lines) and sorted(hashes) == cases(pilot)
    rows = []
    for seed in cases(pilot):
        file = folder / f"{seed}.csv.gz"
        assert sha(file) == hashes[seed]
        with gzip.open(file, "rt", encoding="utf8") as f:
            part = list(csv.DictReader(f))
        arms = ARMS if seed < 120096 else ("ideal",)
        intended = {
            (seed, a, l, r, s, i)
            for a in arms
            for l in LAYOUTS
            for r in RULES
            for s in SLOTS
            for i in range(6)
        }
        assert len(part) == len(intended)
        assert {
            (
                int(x["seed"]),
                x["arm"],
                x["layout"],
                x["rule"],
                x["schedule"],
                int(x["rotation"]),
            )
            for x in part
        } == intended
        rows += part
    df = pd.DataFrame(rows)
    for col in ["seed", *df.columns[5:]]:
        df[col] = df[col].astype(int)
    assert df.tx.eq(24).all() and df.rx.eq(120).all()
    assert df.exposure.eq(np.where(df.arm.eq("release"), 250, 310)).all()
    assert df.area.between(0, df.exposure).all() and df.completed.between(0, 10).all()
    assert df.loc[~df.arm.isin(["fifo", "combined"]), "lag"].eq(24).all()
    assert df.loc[~df.arm.isin(["separate", "combined"]), "blocked"].eq(0).all()
    return df


def draws(n, k):
    return np.random.default_rng(k).integers(0, n, size=(10000, n))


def stats(v, draw):
    v = np.asarray(v, float)
    assert len(v) == draw.shape[1]
    boot = v[draw].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(
        mean=v.mean(),
        lo=lo,
        hi=hi,
        n=len(v),
        positive=int((v > 1e-10).sum()),
        zero=int((abs(v) <= 1e-10).sum()),
        negative=int((v < -1e-10).sum()),
    )


def holm(ps):
    ix = np.argsort(ps)
    adj = np.zeros(len(ix))
    adj[ix] = np.minimum(1, np.maximum.accumulate(np.array(ps)[ix] * np.arange(len(ix), 0, -1)))
    return adj


def estimates(df, out):
    assert len(df) == 73728
    out.mkdir(parents=True, exist_ok=True)
    df["success"] = df.completed.eq(10).astype(int)
    grp = df.groupby(["arm", "layout", "rule", "schedule", "seed"], sort=True).agg(
        area=("area", "sum"),
        exposure=("exposure", "sum"),
        completion=("completed", "sum"),
        travel=("distance", "mean"),
        entries=("entries", "mean"),
        blocked=("blocked", "mean"),
        latency=("lag", "sum"),
        overlap=("overlap", "mean"),
        success=("success", "mean"),
    )
    grp["loss"] = 100 * grp.area / grp.exposure
    grp["completion"] *= 100 / 60
    grp["latency"] /= 144
    grp["success"] *= 100
    grp.to_csv(out / "by_seed.csv", lineterminator="\n")
    ix = {192: draws(192, 171001), 96: draws(96, 171002)}

    def gap(a, l, r):
        g = grp.loc[(a, l, r)]
        sy, ev = [g.loc[s].sort_index() for s in SLOTS]
        assert sy.index.equals(ev.index)
        assert np.array_equal(sy.exposure, ev.exposure)
        return (100 * (sy.area - ev.area) / sy.exposure).to_numpy()

    def j(a, r):
        return gap(a, "compact", r) - gap(a, "dispersed", r)

    rv = gap("ideal", "dispersed", "reserve")
    tests = {
        "compact reserve": gap("ideal", "compact", "reserve"),
        "dispersed reserve": rv,
        "J reserve - J cbaa": j("ideal", "reserve") - j("ideal", "cbaa"),
        "J reserve - J acbba": j("ideal", "reserve") - j("ideal", "acbba"),
        "D arrival - D reserve dispersed": gap("ideal", "dispersed", "arrival") - rv,
    }
    results = []
    for label, v in tests.items():
        t, p = ttest_1samp(v, 0)
        results.append(
            dict(contrast=label, **stats(v, ix[192]), t=t, p=p, dz=v.mean() / v.std(ddof=1))
        )
    tbl = pd.DataFrame(results)
    tbl["p_holm"] = holm(tbl.p)
    tbl.to_csv(out / "tests.csv", index=False, lineterminator="\n")
    print(tbl.to_string(index=False))
    summary = []
    pairs = []
    changes = []
    for a in ARMS:
        n = 192 if a == "ideal" else 96
        for r in RULES:
            u, v = [gap(a, l, r) for l in LAYOUTS]
            pairs.append(
                dict(
                    arm=a,
                    rule=r,
                    **stats(u - v, ix[n]),
                    plus_minus=int(((u > 0) & (v < 0)).sum()),
                    minus_plus=int(((u < 0) & (v > 0)).sum()),
                    both_positive=int(((u > 0) & (v > 0)).sum()),
                    both_negative=int(((u < 0) & (v < 0)).sum()),
                    any_tie=int(((u == 0) | (v == 0)).sum()),
                )
            )
            for l in LAYOUTS:
                g = grp.loc[(a, l, r)]
                for metric in [
                    "loss",
                    "completion",
                    "travel",
                    "entries",
                    "blocked",
                    "latency",
                    "overlap",
                    "success",
                ]:
                    sy, ev = [g.loc[s][metric].sort_index().to_numpy() for s in SLOTS]
                    d = gap(a, l, r) if metric == "loss" else sy - ev
                    summary.append(
                        dict(
                            arm=a,
                            rule=r,
                            layout=l,
                            metric=metric,
                            sync=sy.mean(),
                            even=ev.mean(),
                            **stats(d, ix[n]),
                        )
                    )
                if a != "ideal":
                    base = gap("ideal", l, r)[:n]
                    changes.append(
                        dict(
                            arm=a,
                            rule=r,
                            layout=l,
                            ideal_96=base.mean(),
                            **stats(gap(a, l, r) - base, ix[n]),
                        )
                    )
    for fname, data in [
        ("effects", summary),
        ("interactions", pairs),
        ("sensitivity", changes),
    ]:
        pd.DataFrame(data).to_csv(out / (fname + ".csv"), index=False, lineterminator="\n")
    print("Retained all", len(df), "missions, scenario-level estimates in", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    verify()
    estimates(load(args.folder), args.out)

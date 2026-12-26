import argparse
import csv
from fractions import Fraction
import gzip
from hashlib import sha256
import io
from pathlib import Path
import sys

import numpy as np
from scipy.stats import ttest_1samp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from experiments.follow import reserve, names
from src.model import Case, scenario, simulate, kernel, METRICS, POLICIES

N, M, P, H = 20, 40, 8, 48
F = H // P
SEEDS = range(130000, 130240)
PILOT = range(129990, 129994)
SPREADS = (0.12, 0.25, 0.50, 0.75, 1.0)
ARMS = ("sync", "even", "gate", "gate2", "gate8", "shuffled")
BOOT_SEED = 130240
REPS = 10000
BASE = dict(n=N, density=2, period=P, policy="reserve", horizon=H)
FILES = [
    "proximity/plan.md",
    "proximity/study.py",
    "proximity/test_study.py",
    "experiments/follow.py",
    "src/model.py",
]


def manifest():
    return "".join(
        f"{sha256((ROOT / path).read_bytes()).hexdigest()}  {path}\n" for path in FILES
    )


def detect(pos, radius):

    delta = pos[:, None, :] - pos[None, :, :]
    visible = (delta**2).sum(axis=2) <= radius**2
    np.fill_diagonal(visible, False)
    return visible.sum(axis=1) >= 2


def slot(bit, ranked_slot):
    return np.where(bit, ranked_slot, 0)


def launch(pos, ranked_slot, shuffle):
    zero = np.zeros(len(pos), dtype=bool)
    bits = dict(
        sync=zero, even=~zero, gate=detect(pos, 4), gate2=detect(pos, 2), gate8=detect(pos, 8)
    )
    bits["shuffled"] = bits["gate"][shuffle]
    assert bits["shuffled"].sum() == bits["gate"].sum()
    return bits, {arm: slot(bits[arm], ranked_slot) for arm in ARMS}


def path(offset):

    sent = np.arange(offset, H, P)
    at = np.arange(H + 1)
    stamp = np.full(H + 1, -1)
    stamp[sent + 1] = sent
    last = np.maximum.accumulate(stamp)
    return tuple(np.where(last == -1, -1, at - last))


PATHS = tuple(path(k) for k in range(P))


def rotations(offsets):

    phases = (offsets[None, :] + np.arange(P)[:, None]) % P
    assert len(set(PATHS)) == P
    assert np.array_equal(
        np.sort(phases, axis=0), np.broadcast_to(np.arange(P)[:, None], phases.shape)
    )

    return phases


def cross_check(args, pos, phase, record, early):

    _, tasks, speed, decide, _, coins, order, errors = args
    full = np.tile(phase, (F, 1))
    result = kernel(
        pos.copy(),
        tasks,
        speed,
        decide,
        full,
        coins,
        order,
        errors,
        P,
        H,
        POLICIES.index("reserve"),
        0,
        N,
        2 * N,
        0,
        1,
        0.0,
        False,
    )
    other = dict(zip(METRICS, result[0], strict=True))
    compare(other, record)
    assert other["delivered"] == N * F * (N - 1)
    assert other["useful_time_copies"] == early
    assert np.array_equal(result[4], F * (1 - np.eye(N, dtype=int)))
    peaks = np.array([max(PATHS[k]) for k in phase])
    assert np.array_equal(result[5], peaks[None, :] * (1 - np.eye(N, dtype=int)))


def compare(other, record):
    for key in ("loss", "completion", "duplicate_time", "distance", "changes", "offered"):
        assert abs(record[key] - other[key]) < 1e-8, (key, record[key], other[key])


def writer(file, fields):
    out = csv.DictWriter(file, fields, lineterminator="\n")
    out.writeheader()
    return out


def campaign(directory, pilot):
    seeds = PILOT if pilot else SEEDS
    directory.mkdir(parents=True, exist_ok=False)
    total = audited = baseline = 0
    with (
        (directory / "runs.csv.gz").open("xb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz,
        io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream,
        (directory / "launch.csv").open("x", encoding="utf-8", newline="") as flags,
    ):
        run = writer(
            stream,
            [
                "seed",
                "spread",
                "schedule",
                "rotation",
                *names,
                "area",
                "receipts_by_H",
                "receipts_before_H",
            ],
        )
        launch_log = writer(flags, ["seed", "spread", "schedule", "bits", "offsets"])
        for index, seed in enumerate(seeds):
            args = scenario(Case(seed=seed, layout="uniform", schedule="even", **BASE))
            original, tasks, _, _, phases, *_ = args
            rank = np.random.default_rng([seed, 6]).permutation(N)
            assert np.all(phases == rank * P // N)
            permutation = np.random.default_rng([seed, 13]).permutation(N)
            for spread in SPREADS:
                center = 6 * np.sqrt(N)
                pos = (original - center) * spread + center
                bits, offsets = launch(pos, phases[0], permutation)
                for arm in ARMS:
                    launch_log.writerow(
                        dict(
                            seed=seed,
                            spread=spread,
                            schedule=arm,
                            bits="".join(map(str, bits[arm].astype(int))),
                            offsets="".join(map(str, offsets[arm])),
                        )
                    )
                    for rot, phase in enumerate(rotations(offsets[arm])):
                        r = dict(
                            zip(names, reserve(pos.copy(), tasks, phase, False, H), strict=True)
                        )
                        assert r["offered"] == F * N
                        area = round(r["loss"] * H * M)
                        assert r["loss"] == area / (H * M)
                        receipts = r["offered"] * (N - 1)
                        early = receipts - int((phase == P - 1).sum()) * (N - 1)
                        if pilot:
                            cross_check(args, pos, phase, r, early)
                            audited += 1
                            if arm in ("sync", "even") and spread in (0.12, 1.0):
                                other = simulate(
                                    Case(
                                        seed=seed,
                                        rotation=rot,
                                        schedule=arm,
                                        layout="depot" if spread == 0.12 else "uniform",
                                        **BASE,
                                    )
                                )
                                compare(other, r)
                                baseline += 1
                        run.writerow(
                            dict(
                                seed=seed,
                                spread=spread,
                                schedule=arm,
                                rotation=rot,
                                **r,
                                area=area,
                                receipts_by_H=receipts,
                                receipts_before_H=early,
                            )
                        )
                        total += 1
            if (index + 1) % 20 == 0:
                stream.flush()
                flags.flush()
                print(f"Completed {index + 1} scenarios, {total} runs", flush=True)
    assert total == len(seeds) * len(SPREADS) * len(ARMS) * P
    if pilot:
        assert audited == total and baseline == len(PILOT) * 2 * 2 * P
    print(f"{total} runs, {audited} kernel checks, {baseline} baseline checks", flush=True)


def interval(endpoint_totals):

    lo, hi = Fraction(0), Fraction(1)
    closed_l = closed_h = True
    for compact, full in endpoint_totals:
        slope = int(compact) - int(full)
        if slope == 0 and full >= 0:
            return "empty"
        if slope == 0:
            continue
        cut = Fraction(-int(full), slope)
        if slope > 0 and cut <= hi:
            hi, closed_h = cut, False
        if slope < 0 and cut >= lo:
            lo, closed_l = cut, False
    if hi <= lo:
        return "empty"
    return f"{'[' if closed_l else '('}{lo}, {hi}{']' if closed_h else ')'}"


def holm(p):
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(
        1.0, np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1))
    )
    return adjusted


def analyze(directory):
    metrics = [
        "loss",
        "completion",
        "duplicate_time",
        "distance",
        "changes",
        "repeat",
        "stale",
        "flag_share",
        "nonzero_share",
    ]
    shape = len(SEEDS), len(SPREADS), len(ARMS)
    values = np.empty((*shape, len(metrics)))
    totals = np.zeros(shape, dtype=np.int64)
    with (
        gzip.open(directory / "runs.csv.gz", "rt", encoding="utf-8") as stream,
        (directory / "launch.csv").open(encoding="utf-8") as flags,
    ):
        runs, launches = csv.DictReader(stream), csv.DictReader(flags)
        for i, j, k in np.ndindex(shape):
            key = SEEDS[i], SPREADS[j], ARMS[k]
            entry = next(launches)
            assert (int(entry["seed"]), float(entry["spread"]), entry["schedule"]) == key
            flags_bits = np.array(list(entry["bits"]), dtype=int)
            offset = np.array(list(entry["offsets"]), dtype=int)
            assert len(flags_bits) == len(offset) == N
            block = []
            for rot, phase in enumerate(rotations(offset)):
                row = next(runs)
                assert (int(row["seed"]), float(row["spread"]), row["schedule"]) == key
                assert int(row["rotation"]) == rot
                assert int(row["offered"]) == N * F and int(row["receipts_by_H"]) == N * F * (
                    N - 1
                )
                assert int(row["receipts_before_H"]) == (N * F - (phase == P - 1).sum()) * (
                    N - 1
                )
                assert int(row["area"]) / (M * H) == float(row["loss"])
                totals[i, j, k] += int(row["area"])
                block.append([float(row[name]) for name in metrics[:-2]])
            values[i, j, k, :-2] = np.mean(block, axis=0)
            values[i, j, k, -2:] = flags_bits.mean(), (offset != 0).mean()
        assert next(runs, None) is None and next(launches, None) is None
    values[:, :, :, 0] = totals / (M * H * P)
    mixture = (values[:, 0] + values[:, -1]) / 2
    values = np.concatenate([values, mixture[:, None]], axis=1)
    n = len(SEEDS)
    indices = np.random.default_rng(BOOT_SEED).integers(0, n, size=(REPS, n))
    counts = np.zeros((REPS, n))
    np.add.at(counts, (np.arange(REPS)[:, None], indices), 1.0)
    assert np.all(counts.sum(axis=1) == n)
    draws = ((counts @ values.reshape(n, -1)) / n).reshape(REPS, *values.shape[1:])
    means = values.mean(axis=0)
    summary = {}
    with (directory / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        out = writer(f, ["spread", "schedule", "reference", "metric", "mean", "lower", "upper"])
        for ref in ("absolute", "even", "sync", "shuffled"):
            shifted = draws if ref == "absolute" else draws - draws[:, :, [ARMS.index(ref)]]
            estimate = means if ref == "absolute" else means - means[:, [ARMS.index(ref)]]
            lo, hi = np.quantile(shifted, [0.025, 0.975], axis=0, method="linear")
            for j, k, l in np.ndindex(estimate.shape):
                if ARMS[k] == ref or (ref == "shuffled" and ARMS[k] != "gate"):
                    continue
                key = (*SPREADS, "mixture")[j], ARMS[k], ref, metrics[l]
                stats = estimate[j, k, l], lo[j, k, l], hi[j, k, l]
                summary[key] = stats
                out.writerow(dict(zip(out.fieldnames, (*key, *stats), strict=True)))

    gate = ARMS.index("gate")
    primary, endpoints = [], []
    for ref in ("even", "sync"):
        diff = totals[:, :, gate] - totals[:, :, ARMS.index(ref)]
        endpoints.append((diff[:, 0].sum(), diff[:, -1].sum()))
        signs = diff[:, 0] + diff[:, -1]
        vector = signs / (2 * P * M * H)
        test = ttest_1samp(vector, 0.0, alternative="two-sided")
        estimate, lo, hi = summary["mixture", "gate", ref, "loss"]
        assert abs(estimate - vector.mean()) < 1e-12
        primary.append(
            dict(
                reference=ref,
                n=n,
                difference=estimate,
                lower=lo,
                upper=hi,
                t=test.statistic,
                df=n - 1,
                p=test.pvalue,
                below=(signs < 0).sum(),
                tied=(signs == 0).sum(),
                above=(signs > 0).sum(),
                compact_area=int(endpoints[-1][0]),
                full_area=int(endpoints[-1][1]),
            )
        )
    corrected = holm([r["p"] for r in primary])
    for row, adjusted in zip(primary, corrected, strict=True):
        row.update(holm=adjusted, improves=bool(row["difference"] < 0 and adjusted <= 0.05))
    with (directory / "primary.csv").open("w", encoding="utf-8", newline="") as f:
        writer(f, list(primary[0])).writerows(primary)
    (directory / "weights.txt").write_text(
        "Strict sample improvement over both baselines for compact weight in "
        + interval(endpoints)
        + "\n",
        encoding="utf-8",
    )
    print("All runs audited. Summary written to", directory, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require normal Python execution without -O.")
    cli = argparse.ArgumentParser(
        description="Launch sensing under fixed-slot, ideal delivery. Run from the research root."
    )
    cli.add_argument("stage", choices=["pilot", "freeze", "main", "analyze"])
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    if args.stage == "pilot":
        campaign(args.directory, True)
    elif args.stage == "freeze":
        assert (args.directory / "runs.csv.gz").exists()
        with (HERE / "frozen.sha256").open("x", encoding="ascii", newline="") as out:
            out.write(manifest())
    else:
        assert (HERE / "frozen.sha256").read_text(encoding="ascii") == manifest()
        if args.stage == "main":
            campaign(args.directory, False)
        analyze(args.directory)

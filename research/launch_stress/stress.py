import argparse
import csv
from hashlib import sha256
import gzip
import io
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from proximity.study import detect, slot
from src.model import Case, scenario, kernel, METRICS, POLICIES, SCHEDULES, GATES

N, P, H = 20, 8, 48
F = H // P
SEEDS = range(140000, 140192)
ARMS = ("gate", "even", "sync", "random", "half", "noise")
CHANNELS = ("ideal", "fifo")
KEEP = (
    "loss",
    "distance",
    "completion",
    "offered",
    "served",
    "late",
    "delivered",
    "useful_time_copies",
    "pdr",
    "delay",
    "waited",
    "offered_bytes",
)
FILES = (
    "launch_stress/plan.md",
    "launch_stress/stress.py",
    "launch_stress/test_stress.py",
    "src/model.py",
    "proximity/study.py",
    "experiments/follow.py",
)


def manifest():
    return "".join(f"{sha256((ROOT / p).read_bytes()).hexdigest()}  {p}\n" for p in FILES)


def case(seed, schedule="even", channel="ideal", rotation=0):
    return Case(
        seed=seed,
        n=N,
        density=2,
        layout="uniform",
        period=P,
        horizon=H,
        policy="reserve",
        schedule=schedule,
        rotation=rotation,
        channel=channel,
    )


def setup(seed):
    def rng(k):
        return np.random.default_rng([seed, k])

    args = scenario(case(seed))
    spread = rng(14).uniform(0.12, 1.0)
    center = 6 * np.sqrt(N)
    pos = (args[0] - center) * spread + center
    bits = detect(pos, 4)
    flips = rng(17).random(N) < 0.10
    subset = np.zeros(N, dtype=bool)
    subset[rng(16).permutation(N)[:10]] = True
    rank_slot = args[4][0]
    offsets = dict(
        gate=slot(bits, rank_slot),
        even=rank_slot,
        sync=np.zeros(N, dtype=int),
        random=rng(15).integers(P, size=N),
        half=slot(subset, rank_slot),
        noise=slot(bits ^ flips, rank_slot),
    )
    assert subset.sum() == 10 and len(offsets) == len(ARMS)
    return args, pos, spread, offsets, (bits, flips, subset)


def run(args, pos, phase, channel):
    _, tasks, speed, decide, _, coins, order, erasures = args
    fixed = np.tile(phase, (F, 1))
    assert channel in CHANNELS
    capacity, limit = (N, 2 * N) if channel == "ideal" else (3, N * F)

    output = kernel(
        pos.copy(),
        tasks,
        speed,
        decide,
        fixed,
        coins,
        order,
        erasures,
        P,
        H,
        POLICIES.index("reserve"),
        SCHEDULES.index("sync"),
        capacity,
        limit,
        GATES.index("live"),
        1,
        0.0,
        False,
    )
    rec = dict(zip(METRICS, output[0], strict=True))
    assert np.all(output[3] == phase)
    assert rec["offered"] == 120 and rec["offered_bytes"] == 122880
    assert rec["overflow"] == rec["erased"] == 0
    assert rec["served"] + rec["late"] == 120
    assert rec["delivered"] == output[4].sum() == rec["served"] * 19
    assert rec["useful_time_copies"] <= rec["delivered"] <= 2280
    assert rec["delay"] >= 1 and rec["pdr"] == rec["delivered"] / 2280
    if channel == "ideal":
        assert rec["delivered"] == 2280 and rec["delay"] == 1
        assert rec["useful_time_copies"] == 2280 - 19 * (phase == 7).sum()
    return rec


def write_csv(f, header):
    w = csv.DictWriter(f, header, lineterminator="\n")
    w.writeheader()
    return w


def campaign(directory):
    directory.mkdir(parents=True, exist_ok=False)
    total = 0
    with (
        (directory / "runs.csv.gz").open("xb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz,
        io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream,
        (directory / "launch.csv").open("x", encoding="utf-8", newline="") as log,
    ):
        out = write_csv(stream, ["seed", "channel", "schedule", "rotation", *METRICS])
        meta = write_csv(log, ["seed", "spread", "bits", "flips", "subset", *ARMS])
        for i, seed in enumerate(SEEDS):
            args, pos, spread, offsets, flags = setup(seed)
            encoded = [
                "".join(str(int(v)) for v in vec)
                for vec in (*flags, *(offsets[a] for a in ARMS))
            ]
            meta.writerow(dict(zip(meta.fieldnames, [seed, spread, *encoded], strict=True)))
            for channel in CHANNELS:
                for arm in ARMS:
                    vectors = (offsets[arm] + np.arange(P)[:, None]) % P
                    assert np.all(np.sort(vectors, axis=0) == np.arange(P)[:, None])
                    for r, phase in enumerate(vectors):
                        record = run(args, pos, phase, channel)
                        out.writerow(
                            dict(seed=seed, channel=channel, schedule=arm, rotation=r, **record)
                        )
                        total += 1
            if (i + 1) % 32 == 0:
                stream.flush()
                log.flush()
                print(i + 1, "complete scenarios,", total, "runs", flush=True)
    assert total == 18432


def analyze(directory):
    n = len(SEEDS)
    matrix = np.zeros((n, len(CHANNELS), len(ARMS), len(KEEP)))
    with gzip.open(directory / "runs.csv.gz", "rt", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        for i, j, k, r in np.ndindex(n, 2, 6, P):
            row = next(rows)
            assert (
                int(row["seed"]),
                row["channel"],
                row["schedule"],
                int(row["rotation"]),
            ) == (SEEDS[i], CHANNELS[j], ARMS[k], r)
            assert float(row["offered"]) == 120 and float(row["offered_bytes"]) == 122880
            assert float(row["delivered"]) == 19 * (120 - float(row["late"]))
            matrix[i, j, k] += np.array([float(row[name]) for name in KEEP]) / P
        assert next(rows, None) is None
    assert np.isfinite(matrix).all()
    sample = np.random.default_rng(140192).integers(0, n, size=(10000, n))
    counts = np.zeros((len(sample), n))
    np.add.at(counts, (np.arange(len(sample))[:, None], sample), 1.0)
    draws = ((counts @ matrix.reshape(n, -1)) / n).reshape(len(sample), 2, 6, len(KEEP))
    with (directory / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        out = write_csv(
            f, ["channel", "schedule", "reference", "metric", "mean", "lower", "upper"]
        )
        for contrast in (False, True):
            estimates = (matrix[:, :, :1] - matrix if contrast else matrix).mean(axis=0)
            simulated = draws[:, :, :1] - draws if contrast else draws
            low, high = np.quantile(simulated, [0.025, 0.975], axis=0, method="linear")
            for j, k, l in np.ndindex(estimates.shape):
                if contrast and k == 0:
                    continue
                schedule, ref = ("gate", ARMS[k]) if contrast else (ARMS[k], "absolute")
                out.writerow(
                    dict(
                        channel=CHANNELS[j],
                        schedule=schedule,
                        reference=ref,
                        metric=KEEP[l],
                        mean=estimates[j, k, l],
                        lower=low[j, k, l],
                        upper=high[j, k, l],
                    )
                )
    print("Verified all main records and wrote", directory / "summary.csv", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O for all assertions.")
    parser = argparse.ArgumentParser(
        description="Evaluate fixed launch choices in the existing reservation simulator."
    )
    parser.add_argument("stage", choices=("freeze", "main", "analyze"))
    parser.add_argument("directory", nargs="?", type=Path, default=HERE / "data")
    args = parser.parse_args()
    if args.stage == "freeze":
        with (HERE / "frozen.sha256").open("x", encoding="ascii", newline="") as f:
            f.write(manifest())
    else:
        assert (HERE / "frozen.sha256").read_text(encoding="ascii") == manifest()
        if args.stage == "main":
            campaign(args.directory)
        analyze(args.directory)

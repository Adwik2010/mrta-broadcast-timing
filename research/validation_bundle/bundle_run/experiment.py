import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import random
import statistics
import time

from .grid import N, PERIOD, STARTS, TASKS, layouts, phases, simulate

H, MAPS = 25, 120
REPS = 20000
METRICS = {
    "loss": ("area", H * TASKS),
    "completion": ("completed", TASKS),
    "duplicates": ("duplicates", 1),
    "distance": ("distance", 1),
    "goal_overlap": ("goal_overlap", 1),
    "deltas": ("deltas", 1),
}


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_map(trial, targets, offsets):
    rows = []
    for start, positions in STARTS.items():
        histories = {}
        for mode in ("sync", "even"):
            histories[mode] = [[] for _ in range(N)]
            for rotation in range(PERIOD):
                slots = phases(mode, rotation, offsets)
                record, age = simulate(targets, positions, slots, H)
                for i, series in enumerate(age):
                    histories[mode][i].append(tuple(series))
                rows.append(
                    dict(
                        trial=trial,
                        start=start,
                        mode=mode,
                        rotation=rotation,
                        slots="-".join(map(str, slots)),
                        **record,
                    )
                )
        for i in range(N):
            assert sorted(histories["sync"][i]) == sorted(histories["even"][i])
            assert len(set(histories["even"][i])) == PERIOD
    return rows


def campaign(out):
    maps, runs = [], []
    start = time.monotonic()
    targets = layouts(MAPS, 20261227)
    offsets = [random.Random(840000 + i).sample(range(N), N) for i in range(MAPS)]
    for i, cells in enumerate(targets):
        maps.append(
            dict(
                trial=i,
                offsets="-".join(map(str, offsets[i])),
                **{f"task{j}": f"{x} {y}" for j, (x, y) in enumerate(cells)},
            )
        )
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i, block in enumerate(pool.map(run_map, range(MAPS), targets, offsets), 1):
            runs.extend(block)
            if i % 20 == 0:
                print(f"Finished {i} maps in {time.monotonic() - start:.1f} s", flush=True)
    assert len(runs) == MAPS * len(STARTS) * 2 * PERIOD
    save(out / "maps.csv", maps)
    save(out / "runs.csv", runs)


def quantile(ordered, p):
    pos = p * (len(ordered) - 1)
    left = int(pos)
    return ordered[left] + (pos - left) * (ordered[left + 1] - ordered[left])


def analyze(out):
    with (out / "runs.csv").open(encoding="utf-8", newline="") as stream:
        raw = list(csv.DictReader(stream))
    n = MAPS
    keyed = {(int(r["trial"]), r["start"], r["mode"], int(r["rotation"])): r for r in raw}
    assert len(raw) == len(keyed) == n * len(STARTS) * 2 * PERIOD
    for r in raw:
        assert int(r["broadcasts"]) == 24 and int(r["deliveries"]) == 120
        assert int(r["area"]) / (H * TASKS) == float(r["loss"])
        assert int(r["completed"]) / TASKS == float(r["completion"])
    paired = []
    summary = []
    for start in STARTS:
        for metric, (key, divisor) in METRICS.items():
            totals = {
                mode: [
                    sum(int(keyed[i, start, mode, rot][key]) for rot in range(PERIOD))
                    for i in range(n)
                ]
                for mode in ("sync", "even")
            }
            differences = [e - s for e, s in zip(totals["even"], totals["sync"])]
            scale = PERIOD * divisor
            for i, d in enumerate(differences):
                paired.append(
                    dict(
                        trial=i,
                        start=start,
                        metric=metric,
                        sync=totals["sync"][i] / scale,
                        even=totals["even"][i] / scale,
                        difference=d / scale,
                    )
                )

            rng = random.Random(20261228)
            draws = sorted(
                sum(rng.choices(differences, k=n)) / (scale * n) for _ in range(REPS)
            )
            summary.append(
                dict(
                    start=start,
                    metric=metric,
                    maps=n,
                    sync=statistics.mean(totals["sync"]) / scale,
                    even=statistics.mean(totals["even"]) / scale,
                    difference=sum(differences) / (scale * n),
                    lower=quantile(draws, 0.025),
                    upper=quantile(draws, 0.975),
                    below=sum(d < 0 for d in differences),
                    equal=differences.count(0),
                    above=sum(d > 0 for d in differences),
                )
            )
    save(out / "paired.csv", paired)
    save(out / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate raw paired runs, audit packet histories and summarize map contrasts."
    )
    parser.add_argument("stage", choices=["main", "summary"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O so that transport assertions execute")
    if args.stage == "summary":
        analyze(args.directory)
    else:
        args.directory.mkdir(exist_ok=False, parents=True)
        campaign(args.directory)
        analyze(args.directory)

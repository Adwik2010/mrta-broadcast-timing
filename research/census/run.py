import argparse
import csv
import gzip
import hashlib
import importlib
import inspect
import io
import itertools as it
import json
from functools import partial
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "CBAA": (
        "validation_cv",
        "upstream",
        "grid",
        "5db5ec0d00aefe62aa24eeaf03a898d794abea18dee2bd4872dc9d92a1dfd4e1",
    ),
    "ACBBA": (
        "validation_bundle",
        ".",
        "bundle_run.grid",
        "d3f00df4f0224e93f85cb8598c5eb337de547004753d27f143bf94757b0bcd13",
    ),
}
CELLS = tuple(range(9))
MAPS = tuple(it.combinations(CELLS, 3))
SYNC = tuple((t, t, t) for t in range(3))
EVEN = tuple(it.permutations(range(3)))
EXTRA = tuple(p for p in it.product(range(3), repeat=3) if len(set(p)) == 2)
FIELDS = (
    "map",
    "starts",
    "H",
    "slots",
    "T0",
    "T1",
    "T2",
    "F",
    "duplicates",
    "distance",
    "goal_overlap",
    "deltas",
    "broadcasts",
    "deliveries",
)


def load_grid(algorithm):

    if not __debug__:
        raise RuntimeError("Run without -O so the harness checks are enabled")
    sys.dont_write_bytecode = True
    directory, subdir, module, digest = PINS[algorithm]
    harness = ROOT / directory
    upstream = harness / subdir
    for path, blob in json.loads((upstream / "PROVENANCE.json").read_text())[
        "git_blobs"
    ].items():
        raw = (upstream / path).read_bytes()
        assert hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() == blob, path
    sys.path.insert(0, str(harness))
    grid = importlib.import_module(module)
    assert hashlib.sha256(Path(grid.__file__).read_bytes()).hexdigest() == digest
    cls = getattr(grid, algorithm + "Allocator")
    assert Path(inspect.getfile(cls)).resolve() == (
        upstream / "known_visit_sim" / "algorithms" / (algorithm + ".py")
    )
    grid.GRID = grid.PERIOD = grid.N = 3
    grid.IDS = tuple(grid.generate_robot_ids(grid.N))

    grid.Robot = partial(grid.Robot, grid_size=grid.GRID)
    assert grid.SIZE == 1206 and tuple(map(int, grid.IDS)) == (0, 1, 2)
    return grid


def code(values):
    return "".join(map(str, values))


def ordered_starts(tasks):
    return it.permutations([c for c in CELLS if c not in tasks], 3)


def coordinates(triple):
    return tuple(divmod(int(c), 3) for c in triple)


def evaluate(grid, tasks, starts, slots, horizon, trace=None):
    trace = [] if trace is None else trace
    metrics, age = grid.simulate(tasks, starts, slots, horizon, trace=trace)
    assert metrics["broadcasts"] == horizon - 1
    assert metrics["deliveries"] == 2 * (horizon - 1)
    for i, s in enumerate(slots):
        assert age[i] == [-1 if t <= s else 1 + (t - s - 1) % 3 for t in range(horizon)]
    first = {}
    for t, _, _, served in trace:
        for cell in served:
            first.setdefault(cell, t)
        if len(first) == 3:
            break

    _, positions, goals, _ = trace[-1]
    for pos, goal in zip(positions, goals):
        cell = grid.step(pos, goal)
        if cell in tasks:
            first.setdefault(cell, horizon)
    times = tuple(first.get(c, 0) for c in tasks)
    assert len(first) == metrics["completed"]
    assert sum(t or horizon for t in times) == metrics["area"]
    return times + (metrics["area"],) + tuple(metrics[k] for k in FIELDS[8:])


def scenario(grid, tasks, starts, schedules):
    t, s = coordinates(tasks), coordinates(starts)
    previous = {}
    for horizon in (13, 25, 49):
        for slots in schedules:
            result = evaluate(grid, t, s, slots, horizon)
            if slots in previous:
                h0, times = previous[slots]
                assert tuple(a if a <= h0 else 0 for a in result[:3]) == times
            previous[slots] = horizon, result[:3]
            yield (code(tasks), code(starts), horizon, code(slots)) + result
        if all(0 not in times for _, times in previous.values()):
            break


def write_rows(path, fields, rows):
    with (
        path.open("xb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as z,
    ):
        with io.TextIOWrapper(z, encoding="ascii", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(fields)
            writer.writerows(rows)


def rows(algorithm, selected, extra):
    grid = load_grid(algorithm)
    schedules = EXTRA if extra else SYNC + EVEN
    start = time.perf_counter()
    for index in selected:
        tasks = MAPS[index]
        for starts in ordered_starts(tasks):
            yield from scenario(grid, tasks, starts, schedules)
        print(
            algorithm,
            index,
            code(tasks),
            "elapsed %.2fs" % (time.perf_counter() - start),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Enumerate exact grid schedules with the existing tick loops and allocator sources."
    )
    parser.add_argument("algorithm", choices=PINS)
    parser.add_argument("destination", type=Path, help="new .csv.gz file")
    parser.add_argument("--extra", action="store_true", help="only the 18 two-slot triples")
    parser.add_argument("--first", type=int, default=0, help="first map index, zero based")
    parser.add_argument("--stop", type=int, default=len(MAPS), help="exclusive map index")
    args = parser.parse_args()
    assert 0 <= args.first < args.stop <= len(MAPS)
    write_rows(
        args.destination, FIELDS, rows(args.algorithm, range(args.first, args.stop), args.extra)
    )

import argparse
import csv
from pathlib import Path
import sys

if __package__:
    from . import analyze, run
else:
    import analyze
    import run


def cells(coords):
    return "".join("-" if p is None else str(3 * p[0] + p[1]) for p in coords)


def replay(algorithm, tasks, starts):
    if (tasks, starts) not in analyze.STARTS:
        raise ValueError(
            "Use an increasing task triple and three distinct, disjoint start cells"
        )
    grid = run.load_grid(algorithm)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ("slots", "tick", "senders", "positions", "goals", "served_before_move", "F")
    )
    for suffix in ("", "_extra"):
        path = Path(__file__).parent / (algorithm + suffix + ".csv.gz")
        seen = set()
        for m, s, h, vector, *metrics in analyze.rows_from(path):
            if (tasks, starts, "13") != (m, s, h):
                continue
            trace = []
            slots = tuple(map(int, vector))
            result = run.evaluate(
                grid, run.coordinates(m), run.coordinates(s), slots, int(h), trace
            )
            assert tuple(map(int, metrics)) == result
            seen.add(vector)
            for t, positions, goals, served in trace:
                senders = run.code(
                    i for i, slot in enumerate(slots) if slot == t % 3 and t < 12
                )
                writer.writerow(
                    (
                        vector,
                        t,
                        senders,
                        cells(positions),
                        cells(goals),
                        cells(sorted(served)),
                        result[3],
                    )
                )
        assert seen == set(analyze.PARTIAL if suffix else analyze.PRIMARY)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Replay one archived map and starting triple. Outputs CSV to stdout."
    )
    p.add_argument("algorithm", choices=run.PINS)
    p.add_argument("tasks")
    p.add_argument("starts")
    args = p.parse_args()
    replay(args.algorithm, args.tasks, args.starts)

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from itertools import groupby, product
import json
from pathlib import Path

if __package__:
    from . import game, run
else:
    import game
    import run

ALGORITHMS = tuple(run.PINS)
OFFSETS = tuple((u, v) for u, v in product(range(3), repeat=2) if u or v)
NAMES = tuple("0%d%d" % p for p in OFFSETS)
PRIMARY = tuple(map(run.code, run.SYNC + run.EVEN))
PARTIAL = tuple(map(run.code, run.EXTRA))
STARTS = [(run.code(m), run.code(s)) for m in run.MAPS for s in run.ordered_starts(m)]


def orbit(u, v):
    return tuple(run.code((t, (u + t) % 3, (v + t) % 3)) for t in range(3))


def unique_nearest(m, s):
    for x, y in run.coordinates(s):
        d = [abs(x - a) + abs(y - b) for a, b in run.coordinates(m)]
        if d.count(min(d)) > 1:
            return False
    return True


def rows_from(path):
    with gzip.open(path, "rt", newline="") as stream:
        records = csv.reader(stream)
        assert next(records) == list(run.FIELDS)
        yield from records


def checked(path, slots):
    stats = Counter()
    scores = {}
    for expected, (key, records) in zip(
        STARTS, groupby(rows_from(path), key=lambda r: tuple(r[:2])), strict=True
    ):
        assert expected == key
        primary, prev = {}, {}
        for h, group in groupby(records, key=lambda r: int(r[2])):
            assert h == (2 * previous_h - 1 if prev else 13) and h <= 49
            assert not prev or any(0 in ts for ts in prev.values())
            current = {}
            for slot, r in zip(slots, group, strict=True):
                assert r[3] == slot and len(r) == len(run.FIELDS)
                a, b, c, f, dup, dist, ov, delta, tx, rx = map(int, r[4:])
                times = a, b, c
                assert min(times) >= 0 and max(times) <= h
                assert sum(t or h for t in times) == f
                assert tx == h - 1 and rx == 2 * tx
                assert 0 <= dup <= dist <= 3 * h and 0 <= ov <= 2 * h and 0 <= delta <= 9 * tx
                if prev:
                    assert tuple(t if t <= previous_h else 0 for t in times) == prev[slot]
                current[slot] = times
                stats["runs"] += 1
                if h == 13:
                    primary[slot] = f
                    stats["unfinished"] += 0 in times
                    stats["last_tick"] += h in times
                    stats["latest_service"] = max(stats["latest_service"], max(times))
            prev, previous_h = current, h
        assert previous_h == 49 or all(0 not in ts for ts in prev.values())
        stats["still_unfinished"] += sum(0 in ts for ts in prev.values())
        scores[key] = primary
    return scores, dict(stats)


def read_data(folder, full):
    data, stats = {}, {}
    for name in ALGORITHMS:
        f, stats[name] = checked(folder / (name + ".csv.gz"), PRIMARY)
        if full:
            other, stats[name + "_extra"] = checked(folder / (name + "_extra.csv.gz"), PARTIAL)
            for key in f:
                f[key].update(other[key])
        data[name] = f
    return data, stats


def contrasts(f, full):
    sync = sum(f[s] for s in PRIMARY[:3])
    d6 = 2 * sync - sum(f[s] for s in PRIMARY[3:])
    if not full:
        return [d6]
    d3 = [sync - sum(f[s] for s in orbit(u, v)) for u, v in OFFSETS]
    assert d6 == d3[NAMES.index("012")] + d3[NAMES.index("021")]
    return [d6, *d3]


def by_start(data, full):
    return {key: {a: contrasts(data[a][key], full) for a in ALGORITHMS} for key in STARTS}


def pool_labels(raw):
    by_cells = defaultdict(list)
    for (m, s), row in raw.items():
        by_cells[(m, "".join(sorted(s)))].append(row)
    assert all(len(v) == 6 for v in by_cells.values())
    return {
        k: {a: list(map(sum, zip(*(r[a] for r in rows)))) for a in ALGORITHMS}
        for k, rows in by_cells.items()
    }


def sign(v):
    return int(v > 0) - int(v < 0)


def summarize(raw):
    out = {"n": len(raw)}
    for name in ALGORITHMS:
        values = {k: r[name][0] for k, r in raw.items()}
        hist = Counter(map(sign, values.values()))
        out[name] = dict(
            help=hist[1],
            tie=hist[0],
            hurt=hist[-1],
            sum=sum(values.values()),
            minimum=min(values.values()),
            maximum=max(values.values()),
            both_maps=count_both(values),
        )
    signs = {k: tuple(sign(row[a][0]) for a in ALGORITHMS) for k, row in raw.items()}
    joint = {k: (u if u == v else 0) for k, (u, v) in signs.items()}
    out["same_sign"] = dict(
        help=sum(v > 0 for v in joint.values()),
        hurt=sum(v < 0 for v in joint.values()),
        both_maps=count_both(joint),
    )
    out["cross"] = [
        [sum(v == (a, b) for v in signs.values()) for b in (1, 0, -1)] for a in (1, 0, -1)
    ]
    return out


def count_both(values):
    return len(
        {m for (m, _), d in values.items() if d > 0}
        & {m for (m, _), d in values.items() if d < 0}
    )


def orbit_counts(raw):

    out = {}
    for a in ALGORITHMS:
        out[a] = {}
        for j, slot in enumerate(NAMES, 1):
            hist = Counter(sign(r[a][j]) for r in raw.values())
            out[a][slot] = [hist[1], hist[0], hist[-1]]
    return out


def per_map(raw):
    for m, rows in groupby(raw, key=lambda k: k[0]):
        yield m, {k: raw[k] for k in rows}


def encode(weights, labels):
    return " ".join(f"{labels[i]}={w}" for i, w in weights.items())


def make_games(summary, name, raw):
    games = defaultdict(Counter)
    for m, rows in per_map(raw):
        starts = [s for _, s in rows]
        for who in (*ALGORITHMS, "both"):
            methods = ALGORITHMS if who == "both" else [who]
            columns = [a + "/" + s for a in methods for s in NAMES]
            base = [[v for a in methods for v in row[a][1:]] for row in rows.values()]
            strict, single = [], []
            for direction, polarity in (("help", 1), ("hurt", -1)):
                matrix = [[polarity * b for b in row] for row in base]
                r, c, value = game.solve(matrix)
                strict.append(value > 0)
                single.append(any(min(row) > 0 for row in matrix))
                games[who][direction] += strict[-1]
                games[who][direction + "_single"] += single[-1]

                denominator = 3 if name == "ordered" else 18
                yield (
                    m,
                    name,
                    who,
                    direction,
                    str(value / denominator),
                    encode(r, starts),
                    encode(c, columns),
                )
            games[who]["both_signs"] += all(strict)
            games[who]["both_single"] += all(single)
    summary[name]["games"] = {k: dict(v) for k, v in games.items()}


def write_reports(data, stats, full, dest):
    results = {"files": stats}
    scenarios = by_start(data, full)
    results["ordered"] = summarize(scenarios)
    results["nearest_unique"] = summarize(
        {k: v for k, v in scenarios.items() if unique_nearest(*k)}
    )
    pooled = pool_labels(scenarios)
    results["unordered"] = summarize(pooled)
    if full:
        results["orbit_counts"] = orbit_counts(scenarios)
        header = ["map", "starts", "unique_nearest"]
        header += [a + "_" + v for a in ALGORITHMS for v in ["D6", *NAMES]]
        run.write_rows(
            dest / "contrasts.csv.gz",
            header,
            (
                [*k, int(unique_nearest(*k)), *r["CBAA"], *r["ACBBA"]]
                for k, r in scenarios.items()
            ),
        )
        with (dest / "games.csv").open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                ["map", "labels", "algorithm", "direction", "value", "rows", "columns"]
            )
            for kind, raw in (("ordered", scenarios), ("unordered", pooled)):
                writer.writerows(make_games(results, kind, raw))
        with (dest / "summary.json").open("x") as f:
            json.dump(results, f, indent=2)
            f.write("\n")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Validate census rows and compute exact comparisons and offset game certificates."
    )
    p.add_argument("folder", type=Path)
    p.add_argument("--primary", action="store_true", help="only print even-spacing summaries")
    args = p.parse_args()
    assert __debug__
    full = not args.primary
    print(json.dumps(write_reports(*read_data(args.folder, full), full, args.folder), indent=2))

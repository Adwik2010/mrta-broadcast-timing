from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics
import unittest

from grid import (
    EDGE,
    GRID,
    HEADER,
    IDS,
    N,
    PERIOD,
    SIZE,
    STARTS,
    TASKS,
    UPSTREAM,
    Robot,
    decode,
    encode,
    layouts,
    phases,
    simulate,
)
from experiment import H, METRICS

ROOT = Path(__file__).resolve().parent


def read_rows(folder, name):
    with (ROOT / folder / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class GridTests(unittest.TestCase):
    def test_source_and_freeze(self):
        source = json.loads((UPSTREAM / "PROVENANCE.json").read_text())
        self.assertEqual(source["commit"], "6c7b7e5ac508a9a50cdd2938ca02c0da023c9e1e")
        for name, expected in source["git_blobs"].items():
            data = (UPSTREAM / name).read_bytes()
            blob = f"blob {len(data)}\0".encode() + data
            self.assertEqual(hashlib.sha1(blob).hexdigest(), expected)
        for line in (ROOT / "frozen.txt").read_text().splitlines()[4:]:
            expected, name = line.split()
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), expected)

    def test_claim_receipt_and_release(self):
        targets = [(3, 0), (4, 0)]
        a, b = [Robot(i, (0, 0), set(targets)) for i in IDS[:2]]
        self.assertEqual(a.decide(), targets[0])
        self.assertEqual(b.decide(), targets[0])
        self.assertEqual(a.buffer[0]["bid"], -3.0)
        saved = a.buffer.copy()
        packet = encode(a, targets, 0)
        self.assertEqual(len(packet), 1206)
        self.assertEqual(decode(packet, targets), (0, 0, set(), saved))
        b.allocator.handle_cbaa_message(b, decode(packet, targets)[3][0])
        self.assertIsNone(b.current_goal)
        self.assertEqual(b.decide(), targets[1])
        a.mark_done({targets[0]})
        a.decide()
        saved = a.buffer.copy()
        self.assertTrue(any(item.get("released_winner") == IDS[0] for item in saved))
        self.assertEqual(decode(encode(a, targets, 1), targets), (0, 1, {targets[0]}, saved))
        empty = encode(a, targets, 2)
        self.assertEqual(len(empty), SIZE)
        self.assertEqual(empty[HEADER.size :], bytes(SIZE - HEADER.size))

    def test_delivery_ages_and_silent_control(self):
        targets = layouts(1, 20261224)[0]
        reference = None
        for mode in ("sync", "even"):
            for rot in range(PERIOD):
                slots = phases(mode, rot, [2, 4, 1, 5, 0, 3])
                trace = []
                row, ages = simulate(targets, EDGE, slots, H, read_packets=False, trace=trace)
                self.assertEqual((row["broadcasts"], row["deliveries"]), (24, 120))
                for slot, series in zip(slots, ages):
                    expected = [
                        -1 if t <= slot else 1 + (t - 1 - slot) % PERIOD for t in range(H)
                    ]
                    self.assertEqual(series, expected)
                if reference is None:
                    reference = trace
                self.assertEqual(reference, trace)

    def test_no_global_completion_leak(self):
        starts = ((0, 0),) + ((9, 0),) * 5
        trace = []
        row, _ = simulate([(1, 0)], starts, (5,) * N, 7, trace=trace)
        self.assertEqual(row["area"], 1)
        self.assertEqual(row["distance"], 31)
        self.assertEqual(trace[5][2], (None,) + ((1, 0),) * 5)
        self.assertEqual(trace[6][2], (None,) * 6)

    def test_deadline_and_simultaneous_first_visits(self):
        for x, area, completed, duplicates in [(1, 1, 1, 5), (7, 7, 1, 5), (8, 7, 0, 0)]:
            row, _ = simulate([(x, 0)], ((0, 0),) * 6, tuple(range(N)), 7)
            self.assertEqual(
                (row["area"], row["completed"], row["duplicates"]),
                (area, completed, duplicates),
            )
            self.assertEqual(row["distance"], N * min(x, 7))
            self.assertEqual(row["loss"], area / 7)


def depot_reference(targets):

    x, y = STARTS["depot"][0]
    remaining = set(targets)
    path = []
    while remaining and len(path) < H:
        a, b = min(remaining, key=lambda c: (abs(c[0] - x) + abs(c[1] - y), c))
        dx = 1 if a > x else -1
        dy = 1 if b > y else -1
        path.extend((v, y) for v in range(x + dx, a + dx, dx))
        path.extend((a, v) for v in range(y + dy, b + dy, dy))
        remaining.remove((a, b))
        x, y = a, b
    path = path[:H]
    done = set(path) & set(targets)
    area = sum(1 + path.index(c) if c in done else H for c in targets)
    visits = sum(path.count(c) for c in targets)
    return area, len(done), N * visits - len(done), N * len(path), (N - 1) * len(path)


class ArchiveTests(unittest.TestCase):
    def test_maps_slots_and_runs(self):
        maps = read_rows("data", "maps.csv")
        pilots = {frozenset(cells) for cells in layouts(6, 20261224)}
        targets = layouts(500, 20261225)
        self.assertEqual(len(maps), len(targets))
        self.assertFalse(pilots & {frozenset(cells) for cells in targets})
        ref = []
        offsets = []
        for i, m in enumerate(maps):
            self.assertEqual(int(m["trial"]), i)
            cells = [tuple(map(int, m[f"task{j}"].split())) for j in range(TASKS)]
            self.assertEqual(cells, targets[i])
            self.assertEqual(len(set(cells)), TASKS)
            self.assertFalse(set(cells).intersection(EDGE))
            self.assertTrue(all(0 <= x < GRID and 0 <= y < GRID for x, y in cells))
            ref.append(depot_reference(cells))
            offsets.append(random.Random(830000 + i).sample(range(N), N))
            self.assertEqual(m["offsets"], "-".join(map(str, offsets[i])))
        runs = read_rows("data", "runs.csv")
        self.assertEqual(len(runs), 12000)
        keys = set()
        for r in runs:
            i, name, mode, rot = int(r["trial"]), r["start"], r["mode"], int(r["rotation"])
            keys.add((i, name, mode, rot))
            self.assertTrue(name in STARTS and mode in {"sync", "even"} and 0 <= rot < PERIOD)
            expected = [(rot + (k if mode == "even" else 0)) % PERIOD for k in offsets[i]]
            self.assertEqual(expected, list(map(int, r["slots"].split("-"))))
            self.assertEqual((r["broadcasts"], r["deliveries"]), ("24", "120"))
            self.assertTrue(0 <= int(r["deltas"]) <= 24 * PERIOD * TASKS)
            if name == "depot":
                fields = ("area", "completed", "duplicates", "distance", "goal_overlap")
                self.assertEqual(tuple(int(r[f]) for f in fields), ref[i])
        self.assertEqual(len(keys), len(runs))

    def test_summary_from_totals(self):
        totals = defaultdict(int)
        for r in read_rows("data", "runs.csv"):
            for metric, (key, _) in METRICS.items():
                totals[r["start"], metric, r["mode"]] += int(r[key])
        summary = read_rows("data", "summary.csv")
        self.assertEqual(len(summary), 2 * len(METRICS))
        by_map = defaultdict(list)
        for row in read_rows("data", "paired.csv"):
            key = row["start"], row["metric"]
            self.assertEqual(len(by_map[key]), int(row["trial"]))
            by_map[key].append(float(row["difference"]))

        draws = defaultdict(list)
        rng = random.Random(20261226)
        for _ in range(20000):
            ids = rng.choices(range(500), k=500)
            for key, values in by_map.items():
                draws[key].append(sum(values[i] for i in ids) / 500)
        for row in summary:
            start, metric = row["start"], row["metric"]
            denominator = 500 * PERIOD * METRICS[metric][1]
            for mode in ("sync", "even"):
                self.assertAlmostEqual(
                    float(row[mode]), totals[start, metric, mode] / denominator
                )
            self.assertAlmostEqual(
                float(row["even"]) - float(row["sync"]), float(row["difference"])
            )
            self.assertEqual(sum(int(row[k]) for k in ("below", "equal", "above")), 500)
            bounds = statistics.quantiles(draws[start, metric], n=40, method="inclusive")
            self.assertAlmostEqual(bounds[0], float(row["lower"]), places=10)
            self.assertAlmostEqual(bounds[-1], float(row["upper"]), places=10)


if __name__ == "__main__":
    unittest.main()

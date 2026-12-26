from collections import defaultdict
import csv
import hashlib
import json
import random
import statistics
import unittest

from .grid import (
    ROOT,
    EDGE,
    HEADER,
    IDS,
    N,
    PERIOD,
    SIZE,
    STARTS,
    TASKS,
    Robot,
    decode,
    encode,
    layouts,
    phases,
    simulate,
)
from .experiment import H, MAPS, METRICS


def rows(name):
    with (ROOT / "data" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class ProtocolTests(unittest.TestCase):
    def test_frozen_and_vendored_sources(self):
        manifest = json.loads((ROOT / "PROVENANCE.json").read_text())
        self.assertEqual(manifest["commit"], "6c7b7e5ac508a9a50cdd2938ca02c0da023c9e1e")
        for name, expected in manifest["git_blobs"].items():
            data = (ROOT / name).read_bytes()
            blob = f"blob {len(data)}\0".encode() + data
            self.assertEqual(hashlib.sha1(blob).hexdigest(), expected)
        verified = 0
        for line in (ROOT / "frozen.txt").read_text().splitlines():
            if len(line.split()[0]) == 64:
                digest, name = line.split()
                self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest)
                verified += 1
        self.assertEqual(verified, 5)

    def test_bundle_and_suffix_release(self):
        tasks = [(2, 0), (4, 0), (6, 0), (8, 0)]
        a, b = [Robot(i, (0, 0), set(tasks)) for i in IDS[:2]]
        for r in (a, b):
            self.assertEqual(r.decide(), tasks[0])
            self.assertEqual(r.acbba_path, tasks[:3])
            self.assertEqual([m["order"] for m in r.buffer], [0, 1, 2])
            self.assertEqual([m["timestamp"] for m in r.buffer], [1, 2, 3])
        before = a.buffer.copy()
        packet = encode(a, tasks, 0)
        self.assertEqual(len(packet), SIZE)
        self.assertEqual(SIZE, 1206)
        self.assertEqual(decode(packet, tasks), (0, 0, set(), before))
        encode(b, tasks, 0)

        b.allocator.handle_acbba_message(b, decode(packet, tasks)[3][1])
        self.assertEqual(b.acbba_path, tasks[:1])
        self.assertEqual(b.acbba_winner_by_cell[tasks[1]], a.rid)
        self.assertIsNone(b.acbba_winner_by_cell[tasks[2]])
        b.buffer.extend(b.allocator.build_acbba_messages(b))
        self.assertTrue(any(m["winner"] == a.rid and m["sender"] == b.rid for m in b.buffer))
        self.assertTrue(any(m["winner"] is None and m["x"] == 6 for m in b.buffer))
        expected = b.buffer.copy()
        self.assertEqual(decode(encode(b, tasks, 1), tasks)[3], expected)
        empty = encode(b, tasks, 2)
        self.assertEqual(empty[HEADER.size :], bytes(SIZE - HEADER.size))

    def test_older_owner_update_is_ignored(self):
        task = (3, 0)
        a = Robot(IDS[0], (0, 0), {task})
        b = Robot(IDS[1], (0, 0), {task})
        a.decide()
        old = a.buffer[0]
        latest = dict(old, timestamp=7.0, bid=-2.0)
        for item in (old, latest, old):
            b.allocator.handle_acbba_message(b, item)
        self.assertEqual(b.acbba_bid_time_by_cell[task], 7.0)
        self.assertEqual(b.acbba_winning_bid_by_cell[task], -2.0)

    def test_silent_control_and_age_vectors(self):
        tasks = layouts(1, 1000001)[0]
        reference = None
        for mode in ("sync", "even"):
            for rot in range(PERIOD):
                slots = phases(mode, rot, [2, 4, 1, 5, 0, 3])
                trace = []
                row, age = simulate(tasks, EDGE, slots, H, read_packets=False, trace=trace)
                self.assertEqual((row["broadcasts"], row["deliveries"]), (24, 120))
                for s, history in zip(slots, age):
                    expected = [-1 if t <= s else 1 + (t - 1 - s) % PERIOD for t in range(H)]
                    self.assertEqual(history, expected)
                if reference is None:
                    reference = trace
                self.assertEqual(reference, trace)

    def test_no_hidden_completion_signal(self):
        trace = []
        starts = ((0, 0),) + ((9, 0),) * 5
        row, _ = simulate([(1, 0)], starts, (5,) * N, 7, trace=trace)
        self.assertEqual(row["area"], 1)
        self.assertEqual(row["distance"], 31)
        self.assertEqual(trace[5][2], (None,) + ((1, 0),) * 5)
        self.assertEqual(trace[6][2], (None,) * 6)

    def test_deadline_and_simultaneous_visits(self):
        for x, area, done, extras in [(1, 1, 1, 5), (7, 7, 1, 5), (8, 7, 0, 0)]:
            row, _ = simulate([(x, 0)], ((0, 0),) * 6, tuple(range(N)), 7)
            self.assertEqual(
                (row["area"], row["completed"], row["duplicates"]), (area, done, extras)
            )
            self.assertEqual(row["distance"], N * min(x, 7))
            self.assertEqual(row["loss"], area / 7)


class ArchiveTests(unittest.TestCase):
    def test_new_maps_and_balanced_slots(self):
        maps = rows("maps.csv")
        targets = layouts(MAPS, 20261227)
        earlier = layouts(500, 20261225) + layouts(6, 20261224)
        distinct = {frozenset(cells) for cells in targets}
        self.assertEqual(len(distinct), 120)
        self.assertFalse(distinct.intersection(frozenset(c) for c in earlier))
        self.assertEqual(len(maps), MAPS)
        offsets = []
        for i, m in enumerate(maps):
            self.assertEqual(int(m["trial"]), i)
            cells = [tuple(map(int, m[f"task{j}"].split())) for j in range(TASKS)]
            self.assertEqual(cells, targets[i])
            self.assertFalse(set(cells).intersection(EDGE))
            offsets.append(random.Random(840000 + i).sample(range(N), N))
            self.assertEqual(m["offsets"], "-".join(map(str, offsets[i])))
        runs = rows("runs.csv")
        self.assertEqual(len(runs), 2880)
        keys = set()
        for r in runs:
            i, name, mode, rot = int(r["trial"]), r["start"], r["mode"], int(r["rotation"])
            keys.add((i, name, mode, rot))
            self.assertTrue(0 <= i < MAPS and name in STARTS and mode in {"sync", "even"})
            self.assertTrue(0 <= rot < PERIOD)
            expected = [(rot + (k if mode == "even" else 0)) % PERIOD for k in offsets[i]]
            self.assertEqual(expected, list(map(int, r["slots"].split("-"))))
            self.assertEqual((r["broadcasts"], r["deliveries"]), ("24", "120"))
            self.assertTrue(0 <= int(r["deltas"]) <= 24 * PERIOD * TASKS)
        self.assertEqual(len(keys), len(runs))

    def test_paired_contrasts_and_intervals(self):
        totals = defaultdict(int)
        for r in rows("runs.csv"):
            for metric, (key, _) in METRICS.items():
                totals[r["start"], metric, r["mode"], int(r["trial"])] += int(r[key])
        by_map = defaultdict(list)
        for row in rows("paired.csv"):
            start, metric, i = row["start"], row["metric"], int(row["trial"])
            denominator = PERIOD * METRICS[metric][1]
            self.assertEqual(len(by_map[start, metric]), i)
            for mode in ("sync", "even"):
                self.assertEqual(float(row[mode]), totals[start, metric, mode, i] / denominator)
            d = totals[start, metric, "even", i] - totals[start, metric, "sync", i]
            self.assertEqual(float(row["difference"]), d / denominator)
            by_map[start, metric].append(d / denominator)

        draws = defaultdict(list)
        rng = random.Random(20261228)
        for _ in range(20000):
            idx = rng.choices(range(MAPS), k=MAPS)
            for k, values in by_map.items():
                draws[k].append(sum(values[i] for i in idx) / MAPS)
        summary = rows("summary.csv")
        self.assertEqual(len(summary), 12)
        for row in summary:
            key = (row["start"], row["metric"])
            v = by_map[key]
            self.assertEqual(len(v), MAPS)
            self.assertAlmostEqual(sum(v) / MAPS, float(row["difference"]))
            self.assertEqual(sum(d < 0 for d in v), int(row["below"]))
            self.assertEqual(v.count(0), int(row["equal"]))
            self.assertEqual(sum(d > 0 for d in v), int(row["above"]))
            bounds = statistics.quantiles(draws[key], n=40, method="inclusive")
            self.assertAlmostEqual(bounds[0], float(row["lower"]), places=10)
            self.assertAlmostEqual(bounds[-1], float(row["upper"]), places=10)


if __name__ == "__main__":
    unittest.main()

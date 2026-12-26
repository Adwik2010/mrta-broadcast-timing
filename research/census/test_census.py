import csv
from fractions import Fraction
from itertools import permutations, product
import json
from pathlib import Path
import subprocess
import sys
import unittest

from . import analyze, game, run

HERE = Path(__file__).resolve().parent


def replay(name):

    grid = run.load_grid(name)
    for suffix in ("", "_extra"):
        for m, s, h, slots, *values in analyze.rows_from(HERE / f"{name}{suffix}.csv.gz"):
            if (
                m not in ("012", "048", "678")
                or s != "".join(c for c in "012345678" if c not in m)[:3]
            ):
                continue
            tasks, starts = run.coordinates(m), run.coordinates(s)
            result = run.evaluate(grid, tasks, starts, tuple(map(int, slots)), int(h))
            assert result == tuple(map(int, values))
    tasks, starts = run.coordinates("048"), run.coordinates("215")
    blind = []
    for slots in product(range(3), repeat=3):
        trace = []
        metrics, age = grid.simulate(tasks, starts, slots, 13, read_packets=False, trace=trace)
        assert metrics["broadcasts"] == 12 and metrics["deliveries"] == 24
        blind.append(trace)
    assert all(tr == blind[0] for tr in blind)


class CensusTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data, cls.stats = analyze.read_data(HERE, True)
        cls.raw = analyze.by_start(data, True)
        cls.pooled = analyze.pool_labels(cls.raw)
        cls.summary = json.loads((HERE / "summary.json").read_text())

    def test_archive(self):
        self.assertEqual(self.stats, self.summary["files"])
        self.assertEqual(analyze.orbit_counts(self.raw), self.summary["orbit_counts"])
        self.assertEqual(len(self.raw), 84 * 120)
        self.assertEqual(len(self.pooled), 84 * 20)
        self.assertEqual(len(set(analyze.PRIMARY + analyze.PARTIAL)), 27)
        self.assertEqual(
            {run.code(x) for x in product(range(3), repeat=3)},
            set(analyze.PRIMARY + analyze.PARTIAL),
        )
        self.assertEqual(
            {analyze.orbit(u, v)[0] for u, v in analyze.OFFSETS}, set(analyze.NAMES)
        )

        rotated = [
            run.code((s + t) % 3 for s in p) for p in permutations(range(3)) for t in range(3)
        ]
        self.assertEqual(sorted(rotated), sorted(analyze.PRIMARY[3:] * 3))
        for mode, rows in (
            ("ordered", self.raw),
            ("unordered", self.pooled),
            (
                "nearest_unique",
                {k: r for k, r in self.raw.items() if analyze.unique_nearest(*k)},
            ),
        ):
            reported = self.summary[mode].copy()
            reported.pop("games", None)
            self.assertEqual(analyze.summarize(rows), reported)

        import gzip

        with gzip.open(HERE / "contrasts.csv.gz", "rt") as f:
            records = csv.reader(f)
            next(records)
            for r, (key, row) in zip(records, self.raw.items(), strict=True):
                self.assertEqual(tuple(r[:2]), key)
                self.assertEqual(
                    list(map(int, r[2:])),
                    [int(analyze.unique_nearest(*key)), *row["CBAA"], *row["ACBBA"]],
                )

    def test_polarity_and_game(self):
        f = {s: 8 if s in analyze.PRIMARY[:3] else 5 for s in analyze.PRIMARY + analyze.PARTIAL}
        self.assertEqual(analyze.contrasts(f, True), [18] + [9] * 8)
        self.assertEqual(game.solve([[1, -1], [-1, 1]])[2], 0)
        self.assertEqual(game.solve([[-7, -1], [-3, -6]])[2], Fraction(-13, 3))
        self.assertEqual(game.solve([[2, 0], [0, 1]])[2], Fraction(2, 3))

    def test_compact_certificates(self):
        self.assertEqual(
            analyze.NAMES, ("001", "002", "010", "011", "012", "020", "021", "022")
        )
        for s, expected in (("064", [4, 6]), ("067", [-1, -2])):
            row = self.raw["135", s]
            self.assertEqual([row[a][0] for a in analyze.ALGORITHMS], expected)
        self.assertEqual(self.raw["136", "548"]["ACBBA"][1:], [2, 2, 4, 4, 3, 5, 4, 5])
        self.assertEqual(self.raw["136", "547"]["ACBBA"][1:], [-4, -3, -2, -2, -3, -4, -2, -2])
        self.assertEqual(self.raw["015", "236"]["CBAA"][1:], [0, 0, -1, -1, -1, -1, -1, -1])
        self.assertEqual(self.raw["046", "218"]["CBAA"][1:], [-1, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(analyze.orbit_counts(self.raw)["CBAA"]["002"], [331, 9749, 0])

    def test_all_certificate_bounds(self):

        def parse(s, names):
            d = dict(kv.split("=") for kv in s.split())
            return {names.index(k): int(v) for k, v in d.items()}

        records = set()
        tables = {
            kind: dict(analyze.per_map(raw))
            for kind, raw in (("ordered", self.raw), ("unordered", self.pooled))
        }
        success = {}
        with (HERE / "games.csv").open() as stream:
            for r in csv.DictReader(stream):
                kind, m, who, direction = [
                    r[k] for k in ("labels", "map", "algorithm", "direction")
                ]
                records.add((kind, m, who, direction))
                rows = tables[kind][m]
                algs = analyze.ALGORITHMS if who == "both" else [who]
                row_labels = [s for _, s in rows]
                col_labels = [a + "/" + s for a in algs for s in analyze.NAMES]
                mul = {"help": 1, "hurt": -1}[direction]
                matrix = [[mul * z for a in algs for z in row[a][1:]] for row in rows.values()]
                value = Fraction(r["value"]) * (3 if kind == "ordered" else 18)
                game.certify(
                    matrix, parse(r["rows"], row_labels), parse(r["columns"], col_labels), value
                )
                success[kind, who, m, direction] = (value > 0, any(min(x) > 0 for x in matrix))
        self.assertEqual(len(records), 84 * 2 * 3 * 2)
        for kind, who in product(tables, (*analyze.ALGORITHMS, "both")):
            counts = self.summary[kind]["games"][who]
            for index, both in enumerate(("both_signs", "both_single")):
                outcomes = []
                for d in ("help", "hurt"):
                    passing = {m for m in tables[kind] if success[kind, who, m, d][index]}
                    self.assertEqual(len(passing), counts[d + ("_single" if index else "")])
                    outcomes.append(passing)
                self.assertEqual(len(outcomes[0] & outcomes[1]), counts[both])

    def test_replay_and_blind_control(self):
        for name in run.PINS:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    "from census.test_census import replay; replay(%r)" % name,
                ],
                cwd=run.ROOT,
                check=True,
            )

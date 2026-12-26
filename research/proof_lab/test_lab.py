import csv
import gzip
import json
from fractions import Fraction
import itertools
from pathlib import Path
import unittest

if __package__:
    from . import build
else:
    import build

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "boundary" / "data"
CODES = ("328", "C85", "0CD", "3D8", "ED5")
RULES = ("CBAA", "ACBBA")
OFFSETS = ("000", "001", "002", "010", "011", "012", "020", "021", "022")


def from_html(page_name="index.html", field="records"):
    page = (HERE / page_name).read_text(encoding="utf8")
    return json.loads(page.split(f'id="{field}">')[1].split("</script>")[0])


def by_relative_slot(data, codes=CODES):

    out = {o: [] for o in OFFSETS}
    for start in codes:
        bins = {o: [] for o in OFFSETS}
        for slots, ts in data[start].items():
            a, b, c = map(int, slots)
            key = f"0{(b - a) % 3}{(c - a) % 3}"
            bins[key].append(sum(ts))
        for o, scores in bins.items():
            if len(scores) != 3:
                raise ValueError("Missing rotations")
            out[o].append(sum(bins["000"]) - sum(scores))
    return out


class ProofLab(unittest.TestCase):
    def test_page_is_current(self):
        self.assertEqual(
            build.render(build.extract(SOURCE)),
            (HERE / "index.html").read_text(encoding="utf8"),
        )

    def test_extract_against_sources(self):
        raw = from_html()
        self.assertEqual(set(raw), set(RULES))
        triples = {"".join(v) for v in itertools.product("012", repeat=3)}
        for rule in RULES:
            remaining = {(s, t) for s in CODES for t in triples}
            self.assertEqual(set(raw[rule]), set(CODES))
            for s in CODES:
                self.assertEqual(set(raw[rule][s]), triples)
            with gzip.open(SOURCE / (rule + "A.csv.gz"), "rt", newline="") as f:
                for row in csv.reader(f):
                    if row[0] == "A" and row[2] == "13" and row[1] in CODES:
                        s, t = row[1], row[3]
                        remaining.remove((s, t))
                        ts = raw[rule][s][t]
                        self.assertEqual(ts, list(map(int, row[4:7])))
                        self.assertEqual(sum(ts), int(row[7]))
                        self.assertTrue(1 <= min(ts) <= max(ts) <= 13)
            self.assertFalse(remaining)

    def test_integer_columns(self):
        expected = {
            "CBAA": ((0, 2, 2, 3, 2, 3, 2, 3, 3), (0, -1, -1, -1, -2, -2, -2, -3, -3)),
            "ACBBA": ((0, 2, 6, 3, 3, 6, 7, 6, 6), (0, -3, -6, -5, -4, -3, -4, -5, -4)),
        }
        for r, data in from_html().items():
            m = by_relative_slot(data)
            self.assertEqual(m["000"], [0] * 5)
            groups = tuple(
                tuple(sum(v[sl]) for v in m.values()) for sl in (slice(2), slice(2, None))
            )
            self.assertEqual(groups, expected[r])
            self.assertGreaterEqual(min(groups[0][1:]), 2)
            self.assertLessEqual(max(groups[1][1:]), -1)

    def test_mixtures(self):
        for data in from_html().values():
            m = by_relative_slot(data)
            for weights in itertools.product(range(2), repeat=9):
                total = sum(weights)
                if not total:
                    continue
                q = Fraction(total - weights[0], total)
                means = [
                    Fraction(sum(w * v for w, v in zip(weights, row)), 3 * total)
                    for row in zip(*m.values())
                ]
                self.assertGreaterEqual(sum(means[:2]) / 2, q / 3)
                self.assertLessEqual(sum(means[2:]) / 3, -q / 9)

    def test_failure_stops_generation(self):
        raw = from_html()
        raw["CBAA"]["328"]["001"] = [13, 13, 13]
        with self.assertRaisesRegex(ValueError, "certificate fails"):
            build.render(raw)


ROBUST = SOURCE.parent / "robust_data"
POSITIONS = {
    "38": "201403",
    "145": "031032",
    "16": "142426",
    "44": "052625",
    "82": "022723",
    "196": "041425",
}


class RobustLab(unittest.TestCase):
    def test_build_and_links(self):
        page = (HERE / "robust.html").read_text(encoding="utf8")
        self.assertEqual(page, build.render(*build.extract_robust(ROBUST)))
        self.assertIn('href="index.html"', page)
        self.assertIn('href="robust.html"', (HERE / "index.html").read_text(encoding="utf8"))

    def test_all_six_sources(self):
        all_rows = from_html("robust.html")
        self.assertEqual(from_html("robust.html", "positions"), POSITIONS)
        expected = {
            f"{r}/{axis}/{''.join(order)}"
            for r, axis, order in itertools.product(
                RULES, ("xy", "yx"), itertools.permutations("012")
            )
        }
        self.assertEqual(set(all_rows), expected)
        n = latest = 0
        for sid, code in POSITIONS.items():
            remaining = {
                (p, "".join(v)) for p in expected for v in itertools.product("012", repeat=3)
            }
            with gzip.open(ROBUST / f"r{int(sid):03}.csv.gz", "rt", newline="") as f:
                rows = csv.reader(f)
                next(rows)
                for row in rows:
                    self.assertEqual(row[:2], [sid, code])
                    axis = ("yx", "xy")[int(row[3])]
                    p = "/".join([row[2], axis, row[4]])
                    remaining.remove((p, row[5]))
                    times = all_rows[p][sid][row[5]]
                    self.assertEqual(times, list(map(int, row[6:9])))
                    self.assertGreater(min(times), 0)
                    self.assertEqual(row[9:11], ["24", "48"])
                    latest = max(latest, *times)
                    n += 1
            self.assertFalse(remaining)
        self.assertEqual((n, latest), (3888, 18))

    def test_initial_distances(self):
        for code in POSITIONS.values():
            cells = [tuple(map(int, code[x : x + 2])) for x in (0, 2, 4)]
            nearest = []
            for a, b in cells:
                d = [a + abs(b - 1), abs(a - 4) + abs(b - 6), (7 - a) + abs(b - 1)]
                self.assertEqual(d.count(min(d)), 1)
                nearest.append(d.index(min(d)))
            self.assertLess(len(set(nearest)), 3)

    def test_all_columns_and_joint_mixture(self):
        raw = from_html("robust.html")
        first, last = [], []
        for key in raw:
            matrix = by_relative_slot(raw[key], POSITIONS)
            self.assertEqual(matrix["000"], [0] * 6)
            for off in OFFSETS[1:]:
                first.append(sum(matrix[off][:2]))
                last.append(sum(matrix[off][2:]))
        self.assertEqual((len(first), min(first), max(last)), (192, 2, -1))
        self.assertEqual((sum(first), sum(last)), (2400, -618))

        self.assertEqual(Fraction(sum(first), 216 * 6), Fraction(50, 27))
        self.assertEqual(Fraction(sum(last), 216 * 12), Fraction(-103, 432))

    def test_failure_stops_generation(self):
        raw, codes = build.extract_robust(ROBUST)
        raw["CBAA/xy/012"]["38"]["001"] = [25] * 3
        with self.assertRaisesRegex(ValueError, "certificate fails"):
            build.render(raw, codes)


if __name__ == "__main__":
    unittest.main()

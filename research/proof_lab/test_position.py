from pathlib import Path
import json, unittest, sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from couplings.check import load, PROTOCOLS, A, B, C, D


class TestPosition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        page = (here / "position.html").read_text(encoding="utf8")
        cls.data = json.loads(page.split("const data=")[1].split(";\n")[0])

    def test_entire_matrix(self):
        s, f = load(range(256))
        self.assertEqual(
            self.data["groups"],
            [[[i, 1] for i in A + B], [[i, n] for i, n in {**C, **D}.items()]],
        )
        for i in s:
            self.assertEqual(self.data["starts"][i], [8 * x + y for x, y in s[i]])
            for j, h in enumerate(PROTOCOLS):
                self.assertEqual(
                    self.data["labels"][j], "/".join([h[0], ("xy" if h[1] else "yx"), h[2]])
                )
                for k, z in enumerate(self.data["cols"]):
                    d = sum(
                        f[i, h, (r, r, r)] - f[i, h, tuple((r + int(j)) % 3 for j in z)]
                        for r in range(3)
                    )
                    self.assertEqual(d, self.data["scores"][i][j][k])

    def test_bottom_row(self):
        vals = []
        for i, v in enumerate(self.data["starts"]):
            bits = [int(x % 8 == 0) for x in v]
            u, w = ((x - bits[0]) % 3 for x in bits[1:])
            vals.append([s[3 * u + w] for s in self.data["scores"][i]])
        for group, target in [
            (dict.fromkeys(A, 1), 8),
            (dict.fromkeys(B, 1), 0),
            (C, 8),
            (D, 0),
        ]:
            totals = [sum(vals[i][h] * n for i, n in group.items()) for h in range(24)]
            self.assertEqual(min(totals), target)
        elsewhere = [x for i, v in enumerate(vals) if i not in A + B for x in v]
        self.assertEqual(
            (sum(x > 0 for x in elsewhere), elsewhere.count(0), sum(x < 0 for x in elsewhere)),
            (345, 5436, 219),
        )


if __name__ == "__main__":
    unittest.main()

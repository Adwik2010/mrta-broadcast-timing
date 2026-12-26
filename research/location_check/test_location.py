import unittest
import numpy as np

if __package__:
    from . import study as s
else:
    import study as s
from experiments.follow import reserve, names


class LocationChecks(unittest.TestCase):
    def test_design(self):
        self.assertTrue(set(s.PILOT).isdisjoint(s.TRAIN))
        self.assertTrue(set(s.PILOT).isdisjoint(s.TEST))
        self.assertTrue(set(s.TEST).isdisjoint(s.TRAIN))
        for seed in s.PILOT:
            c, t = s.setups(seed)
            np.testing.assert_allclose(t[2], c[2] + t[1])
            np.testing.assert_array_equal(c[3][1], t[3][1])
            np.testing.assert_array_equal(c[6], t[6])
            self.assertTrue((np.abs(t[1]) + s.HALF * t[4] <= s.HALF).all())

    def test_grid(self):
        for _, _, pos, _, _, offsets, _ in s.setups(159997):
            for q in s.GRID:
                want = [
                    bool(q and max(abs(x - s.HALF), abs(y - s.HALF)) <= s.HALF * q)
                    for x, y in pos
                ]
                bits = s.position_bits(pos, q)
                np.testing.assert_array_equal(bits, want)
                if q in (0, 1):
                    name = "sync" if q == 0 else "even"
                    np.testing.assert_array_equal(s.slot(bits, offsets["even"]), offsets[name])

    def test_exact_center(self):
        pos = np.full((20, 2), s.HALF)
        self.assertFalse(s.position_bits(pos, 0).any())
        self.assertTrue(s.position_bits(pos, 0.1).all())

    def test_ideal_equivalence(self):
        for _, _, pos, args, _, offsets, _ in s.setups(159998):
            for q in s.GRID:
                raw = s.slot(s.position_bits(pos, q), offsets["even"])
                for r in range(8):
                    phase = (raw + r) % 8
                    result = s.base.run(args, pos, phase, "ideal")
                    alt = dict(
                        zip(names, reserve(pos.copy(), args[1], phase, False, 48), strict=True)
                    )
                    for metric in ("loss", "distance", "completion"):
                        self.assertAlmostEqual(alt[metric], result[metric], places=8)

    def test_even_channel(self):
        for _, _, pos, args, _, offsets, _ in s.setups(159999):
            for r in range(8):
                phase = (offsets["even"] + r) % 8
                ideal = s.base.run(args, pos, phase, "ideal")
                fifo = s.base.run(args, pos, phase, "fifo")
                self.assertEqual(fifo, ideal)


if __name__ == "__main__":
    unittest.main()

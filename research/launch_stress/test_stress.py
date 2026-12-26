import unittest
import numpy as np

if __package__:
    from . import stress as s
else:
    import stress as s
from src.model import simulate
from experiments.follow import reserve, names


class StressChecks(unittest.TestCase):
    def test_schedule_inputs(self):
        args, pos, spread, offsets, (bits, flips, subset) = s.setup(139999)
        self.assertTrue(0.12 <= spread <= 1)
        self.assertEqual(sum(subset), 10)
        for i, p in enumerate(pos):
            nearby = sum(j != i and np.linalg.norm(p - q) <= 4 for j, q in enumerate(pos))
            self.assertEqual(nearby >= 2, bits[i])
            ranked = args[4][0, i]
            self.assertEqual(offsets["gate"][i], ranked if bits[i] else 0)
            self.assertEqual(offsets["noise"][i], ranked if bits[i] != flips[i] else 0)
            self.assertEqual(offsets["half"][i], ranked if subset[i] else 0)

    def test_public_baselines(self):
        args, _, _, offsets, _ = s.setup(139998)
        for channel in s.CHANNELS:
            for arm in ("sync", "even"):
                for r in range(8):
                    public = simulate(s.case(139998, arm, channel, r))
                    direct = s.run(args, args[0], (offsets[arm] + r) % 8, channel)
                    for metric in s.METRICS:
                        self.assertEqual(public[metric], direct[metric], metric)

    def test_independent_ideal_simulator(self):
        args, pos, _, offsets, _ = s.setup(139997)
        for phase in offsets.values():
            for r in range(8):
                p = (phase + r) % 8
                other = dict(
                    zip(names, reserve(pos.copy(), args[1], p, False, 48), strict=True)
                )
                direct = s.run(args, pos, p, "ideal")
                for name in (
                    "loss",
                    "completion",
                    "distance",
                    "changes",
                    "duplicate_time",
                    "offered",
                ):
                    self.assertAlmostEqual(other[name], direct[name], places=8)

    def test_late_burst(self):
        args, pos, *_ = s.setup(139996)
        record = s.run(args, pos, np.full(20, 7, dtype=int), "fifo")
        self.assertEqual(record["late"], 17)
        self.assertEqual(record["delivered"], 103 * 19)
        self.assertEqual(record["useful_time_copies"], 100 * 19)


if __name__ == "__main__":
    unittest.main()

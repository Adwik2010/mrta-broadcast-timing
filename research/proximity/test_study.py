from collections import Counter
import unittest
import numpy as np

if __package__:
    from . import study as s
else:
    import study as s


class LaunchTests(unittest.TestCase):
    def test_visibility(self):

        xy = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0], [30.0, 0.0]])
        np.testing.assert_array_equal(s.detect(xy, 4), [True, False, False, False])
        xy[2, 1] = np.nextafter(4.0, np.inf)
        self.assertFalse(s.detect(xy, 4).any())
        self.assertTrue(s.detect(np.zeros((3, 2)), 4).all())
        self.assertFalse(s.detect(np.zeros((2, 2)), 4).any())

    def test_locality_and_slots(self):
        ranked = np.array([5, 7, 2, 0, 1])
        xy = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [18.0, 0.0], [22.0, 0.0]])
        perm = [4, 3, 2, 1, 0]
        bits, base = s.launch(xy, ranked, perm)
        np.testing.assert_array_equal(base["gate"], [5, 7, 2, 0, 0])
        np.testing.assert_array_equal(base["shuffled"], [0, 0, 2, 0, 1])
        np.testing.assert_array_equal(bits["shuffled"], bits["gate"][perm])
        xy[4] = [19.0, 0.0]
        self.assertEqual(s.launch(xy, ranked, perm)[1]["gate"][0], base["gate"][0])
        dense = s.launch(np.zeros((5, 2)), ranked, perm)[1]
        sparse = s.launch(np.arange(10).reshape(5, 2) * 20.0, ranked, perm)[1]
        np.testing.assert_array_equal(dense["gate"], dense["even"])
        np.testing.assert_array_equal(sparse["gate"], sparse["sync"])

    def test_actual_age_histories_and_counts(self):
        offsets = np.arange(s.N) % s.P
        offsets[::2] = 0
        for schedule in (offsets, np.zeros_like(offsets), np.arange(s.N) * s.P // s.N):
            observed = [Counter() for _ in range(s.N)]
            for r, phase in enumerate(s.rotations(schedule)):
                np.testing.assert_array_equal(phase, (schedule + r) % s.P)
                copies = early = broadcasts = 0
                for i, p in enumerate(phase):
                    last, history = None, []
                    for t in range(s.H + 1):
                        if t > 0 and (t - 1) % s.P == p:
                            last = t - 1
                            copies += s.N - 1
                            early += (s.N - 1) * (t < s.H)
                        if t < s.H and t % s.P == p:
                            broadcasts += 1
                        history.append(-1 if last is None else t - last)
                    self.assertEqual(tuple(history), s.path(p))
                    observed[i][tuple(history)] += 1
                self.assertEqual((broadcasts, copies), (120, 2280))
                self.assertEqual(early, 2280 - 19 * sum(phase == 7))
            self.assertTrue(all(hist == Counter(s.PATHS) for hist in observed))

    def test_inference_helpers(self):
        self.assertEqual(s.interval([(-3, 1), (1, -2)]), "(1/4, 2/3)")
        self.assertEqual(s.interval([(-1, -1), (-1, -2)]), "[0, 1]")
        self.assertEqual(s.interval([(0, -1), (-1, 0)]), "(0, 1)")
        self.assertEqual(s.interval([(-2, 1), (0, 0)]), "empty")
        self.assertEqual(s.interval([(-1, 1), (1, -1)]), "empty")
        np.testing.assert_allclose(s.holm([0.12, 0.02]), [0.12, 0.04])
        np.testing.assert_allclose(s.holm([0.04, 0.05]), [0.08, 0.08])


if __name__ == "__main__":
    unittest.main()

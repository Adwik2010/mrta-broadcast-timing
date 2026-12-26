from itertools import product
import numpy as np
from experiments.ties import priority, run_ties
from experiments.follow import reserve


def test_early_tick_wins_even_if_slow():
    for r in range(3):
        assert priority(1, 77, 19, 20, r) < priority(2, 4, 0, 20, r)


def test_priority_encodes_all_three_breaks():
    for t in [0, 1, 47]:
        for r in range(3):
            assert priority(t, t + 6, 0, 20, r) < priority(t, t + 6, 1, 20, r)
            use = (r == 2) or (t == 0 and r == 1)
            assert (priority(t, t + 1, 19, 20, r) < priority(t, t + 6, 0, 20, r)) == use


def test_three_starts_unaffected_by_eta():

    R = 17
    y = np.array([[0.0, 0.0], [2.0 * R + 2, 0.0], [-2.0 * R - 2, 0.0]])
    for start in [[-R - 2] * 3, [-R, R, 3 * R + 2], [-R, 3 * R + 2, R]]:
        x = np.zeros((3, 2))
        x[:, 0] = start
        for phase in product(range(8), repeat=3):
            p = np.array(phase)
            ref = reserve(x.copy(), y, p, False, 80)
            for r in range(3):
                assert run_ties(x.copy(), y, p, r, 80) == ref


def test_earlier_arrival_breaks_a_real_tie():
    x = np.array([[9.0, 0.0], [2.0, 0.0]])
    y = np.array([[0.0, 0.0]])
    p = np.zeros(2, dtype=int)
    original = run_ties(x.copy(), y, p, 0, 16)
    assert original[0] == 9 / 16
    for r in [1, 2]:
        assert run_ties(x.copy(), y, p, r, 16)[0] == 2 / 16

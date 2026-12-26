from src.model import Case, scenario, simulate
from experiments.diagnostic import counterfactual
from experiments.follow import reserve
from analysis.estimate import holm
import numpy as np


def test_slot_counter_definitions():
    for s in ("sync", "even", "random", "jitter", "redraw", "load", "adaptive", "conflict"):
        out, _, _, p, *_ = simulate(Case(seed=4, horizon=48, schedule=s), True)
        changes = int((p[1:] != p[:-1]).sum())
        if s in ("jitter", "redraw"):
            assert changes > 0 and out["switches"] == 0
        else:
            assert changes == out["switches"]


def test_priority_and_waiting():
    for s in ("sync", "even"):
        c = Case(seed=4, n=20, horizon=48, policy="reserve", schedule=s, layout="uniform")
        x, y, _, _, p, *_ = scenario(c)
        original = counterfactual(x.copy(), y, p[0], 0)
        wait = counterfactual(x.copy(), y, p[0], 2)
        fast = counterfactual(x.copy(), y, p[0], 1)
        assert np.allclose(original[:4], reserve(x.copy(), y, p[0], False, 48)[:4])
        if s == "sync":
            assert original == wait
        else:
            assert wait[5] > 0
        assert fast[4] > 0 and fast[5] == 0
        assert original[-1] == wait[-1] == fast[-1] == 120


def test_holm_stepdown():
    np.testing.assert_allclose(holm([0.04, 0.005, 0.009, 0.3]), [0.08, 0.02, 0.027, 0.3])

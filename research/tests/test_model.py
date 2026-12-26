import numpy as np
import pytest
from dataclasses import replace
from src.model import (
    Case,
    simulate,
    scenario,
    apply_packet,
    kernel,
    POLICIES,
    SCHEDULES,
    METRICS,
)


def sim(cell):
    return simulate(cell, trace=True)


@pytest.mark.parametrize("name", SCHEDULES)
def test_seeding_and_volume(name):
    c = Case(5, n=6, horizon=48, schedule=name)
    a = sim(c)
    b = sim(c)
    for v, w in zip(a[1:], b[1:]):
        np.testing.assert_array_equal(v, w)
    assert a[0]["offered"] == 36 and a[0]["offered_bytes"] == 36 * 1024
    assert a[0]["delivered"] == 180 and a[0]["received_bytes"] == 180 * 1024
    assert np.all((a[3] >= 0) & (a[3] < 8))
    assert np.all(a[4] == 6 * (1 - np.eye(6)))
    if name in ("sync", "even", "random"):
        assert np.all(a[3] == a[3][0])


def test_reordering():
    b = np.zeros((2, 1), dtype=np.int32)
    stamps = np.full((2, 2), -1)
    seen = stamps.copy()
    for ts, val in [(1, 4), (0, 5), (2, 2)]:
        apply_packet(0, 1, ts, np.array([val]), b, stamps, seen, 0, np.array([-1, 0]), 4, 0)
    assert b[0, 0] == 4 and stamps[0, 1] == 2


def test_conservation_and_service():
    c = Case(2, horizon=48, channel="fifo")
    s = simulate(c)
    assert (s["served"], s["delay"], s["late"]) == (60, 3, 0)
    b = simulate(replace(c, channel="buffer"))
    assert b["served"] == 24 and b["overflow"] == 36 and b["delay"] == 1.5
    d = simulate(replace(c, schedule="even", channel="buffer"))
    assert d["served"] == 60 and d["delay"] == 1
    late = simulate(replace(c, rotation=7))
    assert late["late"] == 8
    lost = simulate(replace(c, loss_p=1.0))
    assert lost["pdr"] == 0 and np.isnan(lost["delay"]) and lost["age"] == 24.5


@pytest.mark.parametrize("rho", [0.0, 0.8])
def test_ordinal_noise_and_age_path_matching(rho):
    c = Case(8, horizon=48, loss_p=0.25, rho=rho)

    def family(name):
        x = [sim(replace(c, rotation=r, schedule=name)) for r in range(8)]
        age = sum(v[0]["age"] for v in x)
        arrivals = np.stack([v[4] for v in x])
        peaks = np.sort(np.stack([v[5] for v in x]), axis=0)
        return age, arrivals, peaks

    a, b = family("sync"), family("even")
    assert abs(a[0] - b[0]) < 1e-10
    for i in [1, 2]:
        np.testing.assert_array_equal(a[i], b[i])


@pytest.mark.parametrize("policy", POLICIES)
def test_transport_invariance(policy):
    c = Case(6, horizon=48, policy=policy, gate="both")
    x = sim(c)
    for s in ["even", "random", "jitter"]:
        y = sim(replace(c, schedule=s))
        for i in [1, 2]:
            np.testing.assert_array_equal(x[i], y[i])


def test_no_telepathy():
    c = Case(1, horizon=48, loss_p=1.0)
    x = sim(c)
    blind = sim(replace(c, policy="blind", loss_p=0.0, schedule="even"))
    for i in [1, 2]:
        np.testing.assert_array_equal(x[i], blind[i])


def fixture(pos, tasks, policy="auction", phases=None):
    n = len(pos)
    P = 4
    args = list(scenario(Case(n=n, period=P, horizon=8)))
    args[0] = np.array(pos, dtype=float)
    args[1] = np.array(tasks, dtype=float)
    if phases is not None:
        args[4][:] = phases
    v = kernel(*args, P, 8, POLICIES.index(policy), 0, n, 2 * n, 0, 1, 0.0, True)
    return dict(zip(METRICS, v[0])), v[1], v[2]


def test_service_duplicate_tie_and_truncation():
    x, _, _ = fixture([[0, 0], [0, 0]], [[1, 0]])
    assert x["loss"] == 1 / 8 and x["success"] == 1 and x["restricted_time"] == 1
    assert x["duplicate_visits"] == 1 and x["work_fairness"] == 1
    y, _, _ = fixture([[0, 0], [0, 0]], [[12, 0]])
    assert y["loss"] == 1 and y["completion"] == 0 and y["restricted_time"] == 8
    assert y["distance"] == 9 and y["duplicate_time"] == 1


def test_real_conflict_and_resolution():
    _, _, g = fixture([[0, 0], [1, 0]], [[5, 0], [-9, 0]])
    assert tuple(g[0]) == (0, 0) and tuple(g[1]) == (1, 0)
    _, _, g = fixture([[0, 0], [1, 0]], [[5, 0], [-9, 0]], "reserve")
    assert tuple(g[1]) == (0, 1)
    _, _, g = fixture([[0, 0], [1, 0]], [[5, 0], [-9, 0]], "greedy")
    assert tuple(g[1]) == (0, 0)


def test_moving_bid_threshold():
    for off in [0, 0.001, 0.2, 0.999, 1.0, 1.001, 1.5, 2.0]:
        for r in range(4):
            _, _, g = fixture([[off, 0], [0, 0]], [[20, 0]], "moving", [r, r])
            assert np.all(g[: r + 1, 1] == 0)
            assert (g[r + 1, 1] == -1) == (off >= 1.0)
            for p in ["auction", "eta"]:
                _, _, g = fixture([[off, 0], [0, 0]], [[20, 0]], p, [r, r])
                assert g[r + 1, 1] == -1


def test_actual_first_higher_bid():
    for r in range(4):
        ph = (np.arange(4) + r) % 4
        x, _, g = fixture([[0, 0]] * 4, [[19, 0]], phases=ph)
        assert x["loser_ticks"] == sum(min(ph[:j]) + 1 for j in [1, 2, 3])
    x, _, _ = fixture([[0, 0]] * 4, [[19, 0]], "moving")
    assert x["loser_ticks"] == 24


def test_threshold_tie_and_commit_priority():
    _, _, g = fixture([[0, 0], [1, 0]], [[20, 0]], "moving")
    assert np.all(g == 0)
    _, _, g = fixture([[0, 0], [0, 0]], [[20, 0]], "reserve", [3, 0])
    assert np.all(g[:4] == 0) and tuple(g[4]) == (0, -1)

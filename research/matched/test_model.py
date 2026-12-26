from . import model as m


def test_agrees_with_original_harness(monkeypatch):
    monkeypatch.setattr(m, "H", 25)
    for seed in (210001, 210002):
        s = m.scenario(seed)
        for mode in m.SLOTS:
            for i, layout in enumerate(m.LAYOUTS):
                for rule, harness in [("acbba", m.bundle), ("cbaa", m.single)]:
                    for r in (0, 3):
                        a, b = [], []
                        x = m.trial(s, layout, rule, "ideal", mode, r, trace=a)
                        slots = tuple(v[0] for v in m.times(s, mode, r, "ideal"))
                        y, _ = harness.simulate(s["tasks"], s["starts"][i], slots, 25, trace=b)
                        assert a == b
                        assert x["entries"] == y["deltas"]
                        assert x["overlap"] == y["goal_overlap"]
                        assert all(
                            x[key] == y[key] for key in ["area", "completed", "distance"]
                        )


def test_blind_invariance():
    s = m.scenario(210003)
    for rule in m.RULES:
        for arm in m.ARMS:
            a, b = [], []
            for mode, r, log in (("sync", 5, a), ("even", 0, b)):
                x = m.trial(s, "compact", rule, arm, mode, r, True, log)
                assert x["tx"] == 24 and x["rx"] == 120
            assert a == b


def test_release_and_sensing():
    a = m.Agent(0, (1, 1), {(2, 1)}, "acbba")
    a.robot.searched.add((2, 2))
    a.release({(2, 2), (1, 1)})
    assert a.done == {(1, 1)} and (2, 2) not in a.robot.searched
    assert (1, 1) not in a.active and (2, 2) in a.active
    for rule in m.RULES:
        s = m.scenario(210004)
        x = m.trial(s, "dispersed", rule, "release", "even", 3)
        assert x["exposure"] == 250


def test_visibility_and_priorities():

    for rule, answer in [("reserve", (3, 1)), ("arrival", (0, 0))]:
        c = (0, 0)
        a = m.Agent(1, (1, 0), {c, (3, 1)}, rule)
        assert a.decide(0) == c
        assert a.decide(1) == c
        a.read([(0, 0, set(), [(c, (0 if rule == "reserve" else 5, 0))])])
        assert a.decide(2) == answer


def test_motion_exclusion():
    now = [(x, 0) for x in (0, 2, 3, 4, 5, 6)]
    goals = [(1, 0), (1, 0), (4, 0), (3, 0), None, None]
    after, blocked = m.moves(now, goals, m.ID, True)
    assert after == [(1, 0), *now[1:]] and blocked == 3
    after, blocked = m.moves(now, goals, m.ID[::-1], True)
    assert after == [now[0], (1, 0), *now[2:]] and blocked == 3


def test_slip_and_last_drain():
    s = m.scenario(210005)
    s["slips"][1:] = [[1] * m.N for _ in range(3)]
    for arm in m.ARMS:
        for i in m.ID:
            a, b = [sorted(m.times(s, mode, r, arm)[i] for r in m.ID) for mode in m.SLOTS]
            assert a == b
            assert all(5 <= y - x <= 7 for times in a for x, y in zip(times, times[1:]))
    result = m.trial(s, "compact", "reserve", "fifo", "sync", 5)
    assert result["peak"] == 6 and result["lag"] == 84


def test_full_capsule():
    s = m.scenario(210006)
    for rule in ("cbaa", "acbba"):
        a = m.Agent(0, (0, 0), s["tasks"], rule)
        a.decide(0)
        assert a.robot.buffer
        a.robot.buffer = [a.robot.buffer[0]] * 70
        p = a.emit(0, s["tasks"])
        assert len(p) == 1406 and len(m.decode(p, s["tasks"], rule)[3]) == 70

import numpy as np
from src.model import Case, simulate, scenario, kernel
from itertools import product
import csv, gzip


def first_visits(tasks, pos, choice):
    h, n = choice.shape
    arrived = (choice >= 0) & (tasks[choice] == pos[1:]).all(axis=2)
    i, j = arrived.nonzero()
    times = np.full(len(tasks), h + 1)
    np.minimum.at(times, choice[i, j], i + 1)
    return times


count = 0
with gzip.open("replay/main/1_depot_auction.csv.gz", "rt") as f:
    for row in csv.DictReader(f):
        c = Case(
            seed=int(row["seed"]),
            horizon=48,
            schedule=row["schedule"],
            rotation=int(row["rotation"]),
        )
        tasks = scenario(c)[1]
        res, pos, goal, ph, arrived, peak = simulate(c, trace=True)
        times = first_visits(tasks, pos, goal)
        assert np.minimum(times, c.horizon).sum() / 960 == float(row["loss"])
        assert (times <= 48).mean() == float(row["completion"])
        count += 1
print(count, "H1 loss and completion independently matched from motion")
tests = 0
for P in range(2, 16):
    R = 3 * P + 2
    H = ((3 * R + 4 + 2 * P + P - 1) // P) * P
    args = list(scenario(Case(n=3, density=1, period=P, horizon=H)))
    args[1] = np.array([[0.0, 0.0], [2 * R + 2.0, 0.0], [-2 * R - 2.0, 0.0]])
    for same in [False, True]:
        totals = np.zeros((P, P), int)
        for a, b, c in product(range(P), repeat=3):
            args[0][:, 0] = [-R - 2] * 3 if same else [-R, R, 3 * R + 2]
            args[0][:, 1] = 0
            args[4][:] = [a, b, c]
            _, pos, goal, *_ = kernel(*args, P, H, 2, 0, 3, 3, 0, 1, 0.0, True)
            ts = first_visits(args[1], pos, goal)
            if same:
                assert ts.tolist() == [R + 2 + 2 * (min(a, b) + 1), 3 * R + 4 + 2 * (a + 1), R]
            else:
                assert ts.tolist() == [R, R, 3 * R + 2 + 2 * max(0, c - a)]
            totals[(b - a) % P, (c - a) % P] += ts.sum()
            tests += 1
        for u, v in product(range(P), repeat=2):
            assert totals[0, 0] - totals[u, v] == (
                2 * u * (P - u) if same else -2 * v * (P - v)
            )
print(tests, "additional proposition service-time and rotation formula checks passed")

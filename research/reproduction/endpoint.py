import math, csv, gzip
from collections import Counter
import numpy as np


def play(seed, spread, sch, r):
    n, m = 20, 40
    side = 12 * np.sqrt(n)
    starts = np.random.default_rng([seed, 1]).random((n, 2)) * side
    pos = ((starts - side / 2) * spread + side / 2).tolist()
    tasks = (np.random.default_rng([seed, 2]).random((m, 2)) * side).tolist()
    rank = np.random.default_rng([seed, 6]).permutation(n)
    phases = [(r + (int(q) * 8 // n if sch == "even" else 0)) % 8 for q in rank]
    anchors = pos.copy()
    first = {}
    goals = [None] * n
    local = [{} for _ in range(n)]
    broadcast = {}
    travel = dups = swaps = repeat = stale = 0
    for tick in range(48):
        prior = set(goals)
        packets = {}
        for i in range(n):
            known = local[i]
            for k, key in broadcast.items():
                if k not in known or known[k] > key:
                    known[k] = key
            old = goals[i]
            if old is None or known[old][1] != i:
                x, y = anchors[i]
                candidate = min(
                    (
                        ((a - x) ** 2 + (b - y) ** 2, k)
                        for k, (a, b) in enumerate(tasks)
                        if k not in known
                    ),
                    default=None,
                )
                goals[i] = None
                if candidate is not None:
                    _, j = candidate
                    goals[i] = j
                    known[j] = (tick, i)
                    if old is not None:
                        swaps += 1
                        if j in first:
                            stale += 1
                        elif j in prior:
                            repeat += 1
            if tick % 8 == phases[i]:
                for k, key in known.items():
                    if k == goals[i] or key[0] == -1:
                        if k not in packets or packets[k] > key:
                            packets[k] = key
        broadcast = packets
        dups += sum(cnt - 1 for task, cnt in Counter(goals).items() if task is not None)
        for i, j in enumerate(goals):
            if j is None:
                continue
            x, y = pos[i]
            dx = tasks[j][0] - x
            dy = tasks[j][1] - y
            d = math.sqrt(dx * dx + dy * dy)
            travel += min(d, 1.0)
            if d <= 1.0:
                first.setdefault(j, tick + 1)
                anchors[i] = pos[i] = tasks[j]
                local[i][j] = (-1, -1)
                goals[i] = None
            else:
                pos[i] = [x + dx / d, y + dy / d]
    loss = sum(first.get(j, 48) for j in range(m)) / (48 * m)
    return loss, len(first) / m, dups, travel, swaps, repeat, stale


seen = 0
maximum = 0
with gzip.open("replay/follow.csv.gz", "rt") as f:
    for row in csv.DictReader(f):
        if row["choice"] != "anchor" or float(row["spread"]) not in (0.12, 1):
            continue
        got = play(
            int(row["seed"]), float(row["spread"]), row["schedule"], int(row["rotation"])
        )
        want = [
            float(row[key])
            for key in (
                "loss",
                "completion",
                "duplicate_time",
                "distance",
                "changes",
                "repeat",
                "stale",
            )
        ]
        errors = [abs(a - b) for a, b in zip(got, want)]
        assert max(errors) < 1e-8, (row, got)
        seen += 1
        maximum = max(maximum, max(errors))
print(seen, "independent endpoint runs passed, max absolute error", maximum)

from pathlib import Path
from itertools import product
from collections import Counter
import random, csv, gzip, sys

if not __debug__:
    raise RuntimeError("Enable assertions")
FOLDER = Path(__file__).resolve().parent


def man(p, t):
    return sum(abs(v - w) for v, w in zip(p, t))


def design(seed):
    cells = list(product(range(19), repeat=2))
    rand = random.Random(seed * 101 + 1)
    while True:
        jobs = rand.sample(cells, 10)
        if sum(8 <= a <= 10 and 8 <= b <= 10 for a, b in jobs) <= 3:
            break
    pos = random.Random(seed * 101 + 3).sample([x for x in cells if x not in jobs], 6)
    ranks = random.Random(seed * 101 + 4).sample(range(6), 6)
    nearest = [sorted((man(cell, task), task) for task in jobs) for cell in pos]
    unique = all(row[0][0] < row[1][0] for row in nearest)
    first = [row[0][1] for row in nearest]
    return unique, len(set(first)) == 6, pos, ranks, jobs, first


def simulate(start, rank, jobs, initial, which, policy, r):

    times = {p: 31 for p in jobs}
    pos = list(start)
    base = list(start)
    priority = [{} for _ in start]
    served = [set() for _ in start]
    goals = initial[:]
    for i, j in enumerate(goals):
        priority[i][j] = (0, i)
    arrivals = []
    duplicates = sent = entries = travel = delivered = 0
    opening = []
    for t in range(31):
        for src, seen, claim in arrivals:
            for i in range(6):
                if i == src:
                    continue
                served[i] |= seen
                if claim is not None:
                    c, k = claim
                    priority[i][c] = min(k, priority[i].get(c, k))
                delivered += 1
        for i in range(6):
            c = goals[i]
            if c is not None and c not in served[i] and priority[i][c][1] == i:
                continue
            can = [p for p in jobs if p not in priority[i] and p not in served[i]]
            new = min(can, key=lambda p: (man(base[i], p), p)) if can else None
            goals[i] = new
            if new is not None:
                priority[i][new] = (t, i)
        if t < 7:
            opening.append((tuple(pos), tuple(goals)))
        a = [g for g in goals if g is not None]
        duplicates += len(a) - len(set(a))
        arrivals = []
        for i in range(6):
            slot = (
                0
                if t < 6 and which == "opening"
                else (r + (rank[i] if policy == "even" else 0)) % 6
            )
            if t >= 24 or t % 6 != slot:
                continue
            c = goals[i]
            arrivals.append(
                (i, served[i].copy(), (c, priority[i][c]) if c is not None else None)
            )
            entries += int(c is not None)
            sent += 1
        for i, c in enumerate(goals):
            if c is None:
                continue
            x, y = pos[i]
            dx, dy = c[0] - x, c[1] - y
            assert dx or dy
            pos[i] = (x + (dx > 0) - (dx < 0), y) if dx else (x, y + (dy > 0) - (dy < 0))
            travel += 1
            if pos[i] in times:
                times[pos[i]] = min(times[pos[i]], t + 1)
                base[i] = pos[i]
                served[i].add(pos[i])

    reached = set.union(*served)
    return (
        min(times.values()),
        sum(times.values()),
        310,
        len(reached),
        travel,
        duplicates,
        0,
        entries,
        sent,
        delivered,
        sent,
        1,
    ), opening


def verify(path):
    fields = "first_service area exposure completed distance overlap blocked entries tx rx lag peak".split()
    count = 0
    with open(path / "screen.csv") as fd:
        for k, row in enumerate(csv.DictReader(fd), 5200000):
            u, d, *args = design(k)
            assert list(map(int, row.values())) == [k, u, d, u and d]
            if not u or not d:
                continue
            seen = set()
            first = None
            with gzip.open(path / f"{k}.csv.gz", "rt") as f:
                for r in csv.DictReader(f):
                    key = r["timing"], r["schedule"], int(r["rotation"])
                    assert int(r["seed"]) == k and key not in seen
                    seen.add(key)
                    actual = tuple(int(r[c]) for c in fields)
                    expected, prefix = simulate(*args, *key)
                    assert actual == expected, (k, key, actual, expected)
                    if key[0] == "opening":
                        if first is None:
                            first = prefix
                        assert first == prefix
                    count += 1
            assert seen == set(product(("periodic", "opening"), ("sync", "even"), range(6)))
    assert k == 5209855 and count == 7680
    print(
        "Verified selection for",
        k - 5199999,
        "keys and",
        count,
        "missions including opening prefixes and all",
        len(fields),
        "metrics.",
    )
    areas = {}
    for row in csv.DictReader(open(FOLDER.parent / "matched/processed/by_seed.csv")):
        if (row["rule"], row["layout"], row["arm"]) == ("reserve", "dispersed", "ideal"):
            areas[int(row["seed"]), row["schedule"]] = int(row["area"])
    v = [areas[i, "sync"] - areas[i, "even"] for i in range(120000, 120192) if design(i)[1]]
    assert len(v) == 26 and sum(x < 0 for x in v) == 18
    print(
        "Previously exposed diagnostic, ties allowed:",
        len(v),
        sum(x < 0 for x in v),
        100 * sum(v) / (1860 * len(v)),
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else FOLDER / "data")

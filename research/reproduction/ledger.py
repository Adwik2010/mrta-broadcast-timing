from numba import njit
import numpy as np, math, csv, gzip


@njit
def check(start, goals, slots, mode):
    n, m = len(start), len(goals)
    x = start.copy()
    home = start.copy()
    free = 10**15
    board = np.full(m, free)
    local_done = np.zeros((n, m), dtype=np.bool_)
    first = np.full(m, 48)
    committed = np.full(n, -1)
    priority = np.full(n, free)
    for t in range(48):
        for i in range(n):
            k = committed[i]
            if k >= 0 and priority[i] <= board[k]:
                continue
            committed[i] = -1
            origin = x if mode == "current" else home
            lo = 1.0e50
            for j in range(m):
                if local_done[i, j]:
                    continue
                d = math.hypot(origin[i, 0] - goals[j, 0], origin[i, 1] - goals[j, 1])
                if d >= lo:
                    continue
                if mode == "auction":
                    p = int(d * 10000 + 0.5) * 100 + i
                    if p >= board[j]:
                        continue
                else:
                    if board[j] != free:
                        continue
                    p = t * 100000 + i
                    if mode == "every" or mode == "initial" and t == 0:
                        duration = math.hypot(x[i, 0] - goals[j, 0], x[i, 1] - goals[j, 1])
                        p += 100 * max(1, math.ceil(duration))
                committed[i] = j
                priority[i] = p
                lo = d
        for i in range(n):
            if slots[i] != t % 8:
                continue
            k = committed[i]
            if k >= 0:
                board[k] = min(board[k], priority[i])
            for j in range(m):
                if local_done[i, j]:
                    board[j] = -1
        for i in range(n):
            j = committed[i]
            if j < 0:
                continue
            dx = goals[j, 0] - x[i, 0]
            dy = goals[j, 1] - x[i, 1]
            rem = math.hypot(dx, dy)
            if rem <= 1:
                x[i] = goals[j]
                home[i] = goals[j]
                committed[i] = -1
                local_done[i, j] = True
                first[j] = min(t + 1, first[j])
            else:
                x[i, 0] += dx / rem
                x[i, 1] += dy / rem
    return first.sum()


def gen(seed, n):
    def rng(k):
        return np.random.default_rng([seed, k])

    return (
        rng(1).random((n, 2)),
        rng(2).random((2 * n, 2)) * 12 * math.sqrt(n),
        rng(6).permutation(n) * 8 // n,
    )


for name, n in [
    ("main/1_depot_auction", 10),
    ("main/1_uniform_auction", 10),
    ("follow", 20),
    ("ties", 20),
]:
    saved = -1
    count = 0
    with gzip.open("replay/" + name + ".csv.gz", "rt") as g:
        for row in csv.DictReader(g):
            seed = int(row["seed"])
            if seed != saved:
                saved = seed
                start, goals, base = gen(seed, n)
            width = (
                float(row["spread"])
                if "spread" in row
                else (1 if row["layout"] == "uniform" else 0.12)
            )
            mode = row.get("rule", row.get("choice", "auction"))
            phase = (
                (base if row["schedule"] == "even" else base * 0) + int(row["rotation"])
            ) % 8
            x = (0.5 + (start - 0.5) * width) * 12 * math.sqrt(n)
            area = check(x, goals, phase, mode)
            assert area == round(float(row["loss"]) * 48 * 2 * n), (name, count, row, area)
            count += 1
    print(name, count, "all exact restricted waits", flush=True)

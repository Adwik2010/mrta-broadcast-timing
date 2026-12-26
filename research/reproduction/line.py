from itertools import product


def play(P, H, start, targets, offsets):
    position = list(start)
    home = list(start)
    first = [None] * 3
    destination = [None] * 3
    local = [{} for _ in range(3)]
    inbox = []
    for tick in range(H):
        for msg in inbox:
            for known in local:
                for j, key in msg.items():
                    if j not in known or known[j] > key:
                        known[j] = key
        inbox = []
        for agent in range(3):
            j = destination[agent]
            known = local[agent]
            if j is None or known[j][1] != agent:
                j = min(
                    (j for j in range(3) if j not in known),
                    key=lambda j: abs(targets[j] - home[agent]),
                    default=None,
                )
                if j is not None:
                    known[j] = (tick, agent)
                destination[agent] = j
            if tick % P == offsets[agent]:
                inbox.append({k: key for k, key in known.items() if k == j or key[0] == -1})
        for agent, j in enumerate(destination):
            if j is None:
                continue
            position[agent] += (targets[j] > position[agent]) - (targets[j] < position[agent])
            if position[agent] == targets[j]:
                if first[j] is None:
                    first[j] = tick + 1
                home[agent] = targets[j]
                local[agent][j] = (-1, -1)
                destination[agent] = None
        if None not in first:
            return first
    raise ValueError("unfinished")


runs = 0
deadline = 0
for P in range(2, 13):
    for R in (2 * P + 1, 3 * P):
        H = 3 * R + 4 + 2 * P
        layouts = [[-R - 2] * 3, [-R, R, 3 * R + 2], [-R, 3 * R + 2, R]]
        targets = [0, 2 * R + 2, -2 * R - 2]
        sync = None
        for u, v in product(range(P), repeat=2):
            totals = [0] * 3
            for a in range(P):
                b, c = (a + u) % P, (a + v) % P
                want = [
                    [R + 2 + 2 * (min(a, b) + 1), 3 * R + 4 + 2 * (a + 1), R],
                    [R, R, 3 * R + 2 + 2 * max(0, c - a)],
                    [R, R, 3 * R + 2 + 2 * max(0, b - a)],
                ]
                for k, start in enumerate(layouts):
                    got = play(P, H, start, targets, (a, b, c))
                    assert got == want[k], (P, R, u, v, a, start, got, want[k])
                    totals[k] += sum(got)
                    runs += 1
                    deadline += max(got) == H
            if sync is None:
                sync = totals
            checks = [x - y for x, y in zip(sync, totals)]
            assert checks == [2 * u * (P - u), -2 * v * (P - v), -2 * u * (P - u)]
            assert (min(checks) >= 0) == (u == v == 0)
print(runs, "independent integer runs passed incl", deadline, "reaching H exactly")

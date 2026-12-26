from itertools import product, permutations
from types import SimpleNamespace
import csv, gzip, sys

sys.path[:0] = ["validation_cv/upstream", "validation_bundle"]
from known_visit_sim.algorithms.CBAA import CBAAAllocator
from known_visit_sim.algorithms.ACBBA import ACBBAAllocator

cells = ((0, 1), (4, 6), (7, 1))
starts = {
    38: ((2, 0), (1, 4), (0, 3)),
    145: ((0, 3), (1, 0), (3, 2)),
    16: ((1, 4), (2, 4), (2, 6)),
    44: ((0, 5), (2, 6), (2, 5)),
    82: ((0, 2), (2, 7), (2, 3)),
    196: ((0, 4), (1, 4), (2, 5)),
}


def evaluate(cls, prior, ordering, initial, slots, mode):
    agents = [
        SimpleNamespace(
            rid=str(i).zfill(2),
            grid_size=8,
            pos=x,
            active_tasks=set(cells),
            target_p={c: 1.0 for c in cells},
            searched=set(),
            current_goal=None,
        )
        for i, x in enumerate(initial)
    ]
    solvers = [cls() for _ in agents]
    for a, b in zip(agents, solvers):
        b.initialize(a)

    def mark(i, cs):
        a = agents[i]
        if a.active_tasks & cs:
            a.active_tasks -= cs
            a.current_goal = None
            solvers[i].on_task_set_changed(a)

    log = {}
    buffers = [[], [], []]
    future = [[] for _ in range(25)]
    index = 0 if prior else 1
    for t in range(25):
        for i, a in enumerate(agents):
            for j, mask, _ in future[t]:
                if j != i:
                    mark(i, mask)
            for j, _, data in future[t]:
                if j != i:
                    for m in data:
                        solvers[i].receive_message(a, m)
            a.current_goal = solvers[i].choose_goal(a).goal
            buffers[i] += solvers[i].make_messages(a)
        if t < 24:
            for j in ordering:
                if slots[j] == t % 3:
                    sent = buffers[j]
                    if mode == "latest":
                        seen = set()
                        rev = []
                        for row in reversed(sent):
                            k = row["x"], row["y"]
                            if k not in seen:
                                rev.append(row)
                                seen.add(k)
                        sent = rev[::-1]
                    if mode == "mask":
                        sent = []
                    future[t + 1].append((j, set(cells) - agents[j].active_tasks, sent))
                    buffers[j] = []
        for i, a in enumerate(agents):
            if a.current_goal is None:
                continue
            k = 1 - index if a.pos[index] == a.current_goal[index] else index
            ds = a.current_goal[k] - a.pos[k]
            d = 1 if ds > 0 else -1
            a.pos = tuple(x + (j == k) * d for j, x in enumerate(a.pos))
            a.searched.add(a.pos)
            if a.pos in cells:
                log.setdefault(a.pos, t + 1)
                mark(i, {a.pos})
        if len(log) == 3:
            return tuple(log[c] for c in cells)
    raise AssertionError


import argparse
from pathlib import Path

assert __debug__
p = argparse.ArgumentParser()
p.add_argument("path", type=Path)
p.add_argument("--every", action="store_true")
a = p.parse_args()
count = 0
for key, start in starts.items():
    for perm in permutations(range(3)):
        if not a.every and perm != (0, 1, 2):
            continue
        code = "".join(map(str, perm))
        initial = [start[i] for i in perm]
        with gzip.open(a.path / f"{key:03}_{code}.csv.gz", "rt") as f:
            raw = {
                (
                    r["rule"],
                    int(r["xfirst"]),
                    tuple(map(int, r["order"])),
                    tuple(map(int, r["phases"])),
                    r["mode"],
                ): tuple(int(r["T" + str(i)]) for i in range(3))
                for r in csv.DictReader(f)
            }
        assert len(raw) == 1944
        for cls, prior, o, s, m in product(
            (CBAAAllocator, ACBBAAllocator),
            (0, 1),
            permutations(range(3)),
            product(range(3), repeat=3),
            ("all", "latest", "mask"),
        ):
            assert evaluate(cls, prior, o, initial, s, m) == raw.pop((cls.name, prior, o, s, m))
            count += 1
        assert not raw
    print(key, count, "verified", flush=True)
assert count == (69984 if a.every else 11664)

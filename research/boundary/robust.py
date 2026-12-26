from .check import CONTROLLERS, IDS, OFFSETS, learn, SimpleNamespace
from itertools import product, permutations
import random, csv, sys, io, gzip, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from argparse import ArgumentParser

T = ((0, 1), (4, 6), (7, 1))
FREE = [c for c in product(range(8), repeat=2) if c not in T]
PROTOCOLS = tuple(product(CONTROLLERS, ((0, 1), (1, 0)), tuple(permutations(IDS))))
TRIPLES = tuple(product(IDS, repeat=3))


def source():
    rng = random.Random(150000)
    keep = []
    while len(keep) < 256:
        s = tuple(rng.sample(FREE, 3))
        if s in keep:
            continue
        near = []
        for x, y in s:
            a = [abs(x - i) + abs(y - j) for i, j in T]
            if a.count(min(a)) != 1:
                break
            near.append(a.index(min(a)))
        if len(near) == 3 and len(set(near)) < 3:
            keep.append(s)
    return keep


def engine(controller, axes, order, start, slots):
    team = []
    for i, pos in enumerate(start):
        a = SimpleNamespace(
            rid=f"{i:02}",
            grid_size=8,
            pos=pos,
            searched=set(),
            active_tasks=set(T),
            target_p=dict.fromkeys(T, 1.0),
            current_goal=None,
            alloc=controller(),
            queue=[],
        )
        a.alloc.initialize(a)
        team.append(a)
    first = {}
    packets = {}
    tx = rx = entries = 0
    for t in range(25):
        for j, a in enumerate(team):
            inbox = [packets[i] for i in order if i != j and i in packets]
            rx += len(inbox)
            for mask, _ in inbox:
                learn(a, mask)
            for _, items in inbox:
                for entry in items:
                    a.alloc.receive_message(a, entry)
        packets = {}
        for j, a in enumerate(team):
            a.current_goal = a.alloc.choose_goal(a).goal
            a.queue.extend(a.alloc.make_messages(a))
            if t < 24 and t % 3 == slots[j]:
                assert len(a.queue) <= 9
                tx += 1
                entries += len(a.queue)
                packets[j] = (set(T) - a.active_tasks, a.queue)
                a.queue = []
        for a in team:
            if a.current_goal is None:
                continue
            loc = list(a.pos)
            for dim in axes:
                delta = a.current_goal[dim] - loc[dim]
                if delta:
                    loc[dim] += 1 if delta > 0 else -1
                    break
            a.pos = tuple(loc)
            a.searched.add(a.pos)
            if a.pos in T:
                first.setdefault(a.pos, t + 1)
                learn(a, {a.pos})
    assert tx == 24 and rx == 48
    return *(first.get(c, 0) for c in T), tx, rx, entries


def digits(x):
    return "".join(map(str, x))


def block(args):
    folder, index, start = args
    p = folder / f"r{index:03}.csv.gz"
    content = io.StringIO()
    w = csv.writer(content, lineterminator="\n")
    w.writerow(
        [
            "id",
            "start",
            "rule",
            "xfirst",
            "order",
            "phases",
            "T0",
            "T1",
            "T2",
            "tx",
            "rx",
            "entries",
        ]
    )
    for c, axes, order in PROTOCOLS:
        for slots in TRIPLES:
            w.writerow(
                (
                    index,
                    digits(q for pair in start for q in pair),
                    c.name,
                    int(axes[0] == 0),
                    digits(order),
                    digits(slots),
                    *engine(c, axes, order, start, slots),
                )
            )
    raw = gzip.compress(content.getvalue().encode(), compresslevel=6, mtime=0)
    if p.exists():
        assert gzip.decompress(p.read_bytes()) == content.getvalue().encode()
    else:
        tmp = p.with_suffix(".part")
        tmp.write_bytes(raw)
        os.replace(tmp, p)
    return index


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    opts = p.parse_args()
    opts.dest.mkdir(parents=True, exist_ok=True)
    assert __debug__
    with ProcessPoolExecutor(max_workers=opts.jobs) as pool:
        for i in pool.map(block, [(opts.dest, i, s) for i, s in enumerate(source())]):
            if (i + 1) % 16 == 0:
                print("written", i + 1, flush=True)

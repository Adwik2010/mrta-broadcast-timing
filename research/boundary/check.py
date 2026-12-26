import csv
import gzip
import json
import sys
from itertools import permutations, product
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True
CV, BUNDLE = ROOT / "validation_cv/upstream", ROOT / "validation_bundle"

for rel in ("algorithms/base.py", "core/types.py", "comms/message.py"):
    shared = Path("known_visit_sim") / rel
    assert (CV / shared).read_bytes() == (BUNDLE / shared).read_bytes()
sys.path[:0] = [str(CV), str(BUNDLE)]
from known_visit_sim.algorithms.CBAA import CBAAAllocator
from known_visit_sim.algorithms.ACBBA import ACBBAAllocator

CONTROLLERS = (CBAAAllocator, ACBBAAllocator)
TARGETS = ((0, 1), (1, 0), (1, 2))
STARTS = ("328", "C85", "0CD", "3D8", "ED5")
IDS = (0, 1, 2)
OFFSETS = list(product(IDS, repeat=2))


def learn(robot, cells):
    if robot.active_tasks.intersection(cells):
        robot.active_tasks.difference_update(cells)
        robot.current_goal = None
        robot.alloc.on_task_set_changed(robot)


def run(controller, start, phases, order, axes):
    bots = []
    for i, digit in enumerate(start):
        pos = divmod(int(digit, 16), 4)
        bot = SimpleNamespace(
            rid=f"{i:02}",
            grid_size=4,
            pos=pos,
            searched={pos},
            active_tasks=set(TARGETS),
            target_p=dict.fromkeys(TARGETS, 1.0),
            current_goal=None,
            alloc=controller(),
            queue=[],
        )
        bot.alloc.initialize(bot)
        bots.append(bot)

    first, packets = {}, {}
    distance = duplicates = overlap = sent = broadcasts = deliveries = 0
    for tick in range(13):
        for i, bot in enumerate(bots):
            inbox = [packets[j] for j in order if j != i and j in packets]
            deliveries += len(inbox)
            for mask, _ in inbox:
                learn(bot, mask)
            for _, deltas in inbox:
                for delta in deltas:
                    bot.alloc.receive_message(bot, delta)

        packets = {}
        for i, bot in enumerate(bots):
            bot.current_goal = bot.alloc.choose_goal(bot).goal

            bot.queue.extend(bot.alloc.make_messages(bot))
            if tick < 12 and tick % 3 == phases[i]:
                sent += len(bot.queue)
                broadcasts += 1
                packets[i] = (set(TARGETS) - bot.active_tasks, bot.queue)
                bot.queue = []

        goals = [b.current_goal for b in bots if b.current_goal is not None]
        overlap += len(goals) - len(set(goals))
        for bot in bots:
            if bot.current_goal is None:
                continue
            assert bot.current_goal != bot.pos
            cell = list(bot.pos)
            for axis in axes:
                gap = bot.current_goal[axis] - cell[axis]
                if gap:
                    cell[axis] += 1 if gap > 0 else -1
                    distance += 1
                    break
            bot.pos = tuple(cell)
            bot.searched.add(bot.pos)
            if bot.pos in TARGETS:
                duplicates += bot.pos in first
                first.setdefault(bot.pos, tick + 1)
                learn(bot, {bot.pos})
    times = tuple(first[cell] for cell in TARGETS)
    return (*times, sum(times), duplicates, distance, overlap, sent, broadcasts, deliveries)


def contrasts(rows, group):

    totals = [
        sum(rows[s, (r, (r + u) % 3, (r + v) % 3)][3] for r in IDS for s in group)
        for u, v in OFFSETS
    ]
    return tuple(totals[0] - total for total in totals[1:])


def compare(name, rows):
    fields = "T0 T1 T2 F duplicates distance goal_overlap deltas broadcasts deliveries".split()
    seen = set()
    with gzip.open(HERE / "data" / f"{name}A.csv.gz", "rt") as stream:
        for record in csv.DictReader(stream):
            s = record["starts"]
            if s not in STARTS or record["H"] != "13":
                continue
            key = (s, tuple(map(int, record["slots"])))
            assert record["map"] == "A" and key not in seen
            seen.add(key)
            saved = tuple(int(record[field]) for field in fields)
            assert rows[key] == saved, (name, key, rows[key], saved)
    assert seen == rows.keys() and len(seen) == 135
    print(name, len(seen), "rows agree on all ten output fields")


def replay(controller, order=IDS, axes=(0, 1)):
    return {
        (s, p): run(controller, s, p, order, axes)
        for s in STARTS
        for p in product(IDS, repeat=3)
    }


def main():
    if not __debug__:
        raise RuntimeError("Run this check with Python assertions enabled")
    base = {a: replay(a) for a in CONTROLLERS}
    assert json.loads((HERE / "data/search.json").read_text()) == {
        "help": dict.fromkeys(STARTS[:2], 1),
        "hurt": dict.fromkeys(STARTS[2:], 1),
    }
    print("Orbit order", [f"0{u}{v}" for u, v in OFFSETS[1:]])
    for a, baseline in base.items():
        compare(a.name, baseline)
        for s in STARTS:
            print(s, contrasts(baseline, [s]))
        print("First axis | senders | changed triples | last visit | pair | trio | strict")
        for axes in [(0, 1), (1, 0)]:
            for order in permutations(IDS):
                original = axes == (0, 1) and order == IDS
                rows = baseline if original else replay(a, order, axes)
                changed = sum(rows[k][:3] != baseline[k][:3] for k in rows)
                latest = max(max(row[:3]) for row in rows.values())
                pair, trio = contrasts(rows, STARTS[:2]), contrasts(rows, STARTS[2:])
                strict = min(pair) > 0 > max(trio)
                print(
                    "xy"[axes[0]], "".join(map(str, order)), changed, latest, pair, trio, strict
                )
                if original:
                    assert strict


if __name__ == "__main__":
    main()

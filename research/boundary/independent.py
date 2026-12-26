import argparse
import csv
import gzip
from itertools import permutations, product
from pathlib import Path
from struct import Struct
import sys

HERE = Path(__file__).resolve().parent
CV = HERE.parent / "validation_cv" / "upstream"
BUNDLE = HERE.parent / "validation_bundle"
sys.path[:0] = [str(CV), str(BUNDLE)]
from known_visit_sim.algorithms.CBAA import CBAAAllocator
from known_visit_sim.algorithms.ACBBA import ACBBAAllocator


if not __debug__:
    raise RuntimeError("Run with assertions enabled")
for name, module in tuple(sys.modules.items()):
    if name.startswith("known_visit_sim.") and getattr(module, "__file__", None):
        rel = Path(*name.split(".")).with_suffix(".py")
        source = (BUNDLE if name.endswith(".ACBBA") else CV) / rel
        assert Path(module.__file__).resolve() == source, name
        if not name.endswith((".CBAA", ".ACBBA")):
            assert (BUNDLE / rel).read_bytes() == source.read_bytes(), name

STARTS = {
    38: ((2, 0), (1, 4), (0, 3)),
    145: ((0, 3), (1, 0), (3, 2)),
    16: ((1, 4), (2, 4), (2, 6)),
    44: ((0, 5), (2, 6), (2, 5)),
    82: ((0, 2), (2, 7), (2, 3)),
    196: ((0, 4), (1, 4), (2, 5)),
}
GROUPS = [(38, 145), (16, 44, 82, 196)]
TARGETS = ((0, 1), (4, 6), (7, 1))
IDS = ("00", "01", "02")
R = range(3)
CONFIGS = list(product((CBAAAllocator, ACBBAAllocator), "xy", permutations(R)))
HEADER, SINGLE, BUNDLE_ENTRY = map(Struct, ("<BBHH", "<BBBdBd", "<BBddH"))


class Robot:
    def __init__(self, i, start, algorithm):
        self.rid, self.pos, self.grid_size = IDS[i], start, 8
        self.active_tasks = set(TARGETS)
        self.target_p = dict.fromkeys(TARGETS, 1.0)
        self.searched, self.current_goal = set(), None
        self.outbox = []
        self.allocator = algorithm()
        self.allocator.initialize(self)
        self.build = getattr(self.allocator, f"build_{algorithm.name.lower()}_messages")
        self.receive = getattr(self.allocator, f"handle_{algorithm.name.lower()}_message")

    def complete(self, cells):
        if self.active_tasks & cells:
            self.active_tasks -= cells
            self.current_goal = None
            self.allocator.on_task_set_changed(self)

    def move(self, axis):
        if self.current_goal is None:
            return
        assert self.current_goal in self.active_tasks
        p = list(self.pos)
        for k in (0, 1) if axis == "x" else (1, 0):
            offset = self.current_goal[k] - p[k]
            if offset:
                p[k] += 1 if offset > 0 else -1
                break
        assert tuple(p) != self.pos
        self.pos = tuple(p)
        self.searched.add(self.pos)
        self.complete({self.pos})


def number(winner):
    return 255 if winner is None else IDS.index(winner)


def identifier(code):
    return None if code == 255 else IDS[code]


def encode(e, bundle):
    x, y, win, bid = e["x"], e["y"], number(e["winner"]), e["bid"]
    if not bundle:
        return SINGLE.pack(
            x, y, win, bid, number(e.get("released_winner")), e.get("released_bid", 0.0)
        )
    route = 0
    for c in reversed(e.get("bundle_cells", [])):
        route = route * 16 + 1 + TARGETS.index((c["x"], c["y"]))
    return BUNDLE_ENTRY.pack(TARGETS.index((x, y)), win, bid, e["timestamp"], route)


def decode(data, bundle):
    sender, n, sent, mask = HEADER.unpack_from(data)
    done = {TARGETS[i] for i in R if mask & (1 << i)}
    entries = []
    codec = BUNDLE_ENTRY if bundle else SINGLE
    for values in codec.iter_unpack(data[HEADER.size : HEADER.size + n * codec.size]):
        if bundle:
            idx, win, bid, ts, route = values
            x, y = TARGETS[idx]
            e = dict(type="acbba_entry", timestamp=ts)
            path = []
            while route:
                route, digit = divmod(route, 16)
                path.append(TARGETS[digit - 1])
            if path:
                e.update(
                    order=path.index((x, y)),
                    bundle_size=len(path),
                    bundle_cells=[dict(x=a, y=b) for a, b in path],
                )
        else:
            x, y, win, bid, old, old_bid = values
            e = dict(type="cbaa_entry")
            if win == 255:
                e.update(released_winner=identifier(old), released_bid=old_bid)
        e.update(sender=IDS[sender], x=x, y=y, winner=identifier(win), bid=bid)
        entries.append(e)
    return sender, sent, done, entries


def packet(i, tick, robot, bundle):
    done = set(TARGETS) - robot.active_tasks
    mask = sum(1 << TARGETS.index(c) for c in done)
    assert len(robot.outbox) <= 3 * len(TARGETS)
    head = HEADER.pack(i, len(robot.outbox), tick, mask)
    raw = head + b"".join(encode(e, bundle) for e in robot.outbox)
    wire = raw.ljust(1206, b"\0")
    assert len(wire) == 1206
    assert decode(wire, bundle) == (i, tick, done, robot.outbox)
    robot.outbox.clear()
    return wire


def replay(label, algorithm, axis, order, slots):
    bots = [Robot(i, STARTS[label][i], algorithm) for i in R]
    bundle = algorithm is ACBBAAllocator
    arrivals = [[] for _ in range(25)]

    transmit = [[] for _ in range(25)]
    for i in order:
        for tick in range(slots[i], 24, 3):
            transmit[tick].append(i)
    first = {}
    attempts = entries = area = 0
    delivered = [[0] * 3 for _ in R]
    for t, queue in enumerate(arrivals):
        area += 3 - len(first)
        inbox = [decode(wire, bundle) for wire in queue]
        for i, sent, done, messages in inbox:
            assert sent + 1 == t and sent % 3 == slots[i]
            for j in R:
                if j != i:
                    delivered[i][j] += 1
                    bots[j].complete(done)
        for i, _, _, messages in inbox:
            for message in messages:
                for j in R:
                    if i != j:
                        bots[j].receive(bots[j], message)
        for bot in bots:
            bot.current_goal = bot.allocator.choose_goal(bot).goal
            bot.outbox.extend(bot.build(bot))
        for i in transmit[t]:
            attempts += 1
            entries += len(bots[i].outbox)
            arrivals[t + 1].append(packet(i, t, bots[i], bundle))
        for bot in bots:
            bot.move(axis)
            if bot.pos in TARGETS:
                first.setdefault(bot.pos, t + 1)
    assert attempts == 24
    assert all(delivered[i][j] == (0 if i == j else 8) for i, j in product(R, repeat=2))
    assert len(first) == 3
    times = tuple(first[c] for c in TARGETS)
    assert sum(times) == area
    return times, attempts, sum(map(sum, delivered)), entries


def bounds(rows):
    def cost(label, cfg, r, u, v):
        return sum(rows[label, cfg, (r, (r + u) % 3, (r + v) % 3)][0])

    print("u v  [38,145] min max   [16,44,82,196] min max")
    for u, v in product(R, repeat=2):
        if (u, v) == (0, 0):
            continue
        limits = []
        for group in GROUPS:
            totals = [
                sum(
                    cost(label, cfg, r, 0, 0) - cost(label, cfg, r, u, v)
                    for label in group
                    for r in R
                )
                for cfg in CONFIGS
            ]
            limits.extend((min(totals), max(totals)))
        print(u, v, "    %4d %4d          %4d %4d" % tuple(limits))


def compare(rows):

    def digits(seq):
        return "".join(map(str, seq))

    expected = {}
    for (label, (alg, axis, order), slots), result in rows.items():
        key = label, alg.name, int(axis == "x"), digits(order), digits(slots)
        times, tx, rx, entries = result
        expected[key] = (*times, tx, rx, entries)
    assert len(expected) == len(rows)
    errors = 0
    for label, starts in STARTS.items():
        path = HERE / "robust_data" / f"r{label:03d}.csv.gz"
        with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                assert int(row["id"]) == label and row["start"] == digits(map(digits, starts))
                key = label, row["rule"], int(row["xfirst"]), row["order"], row["phases"]
                obs = tuple(int(row[c]) for c in ("T0", "T1", "T2", "tx", "rx", "entries"))
                ref = expected.pop(key, None)
                if ref != obs:
                    if errors < 10:
                        print(f"{key}: replay {ref}, recorded {obs}")
                    errors += 1
    if errors or expected:
        raise SystemExit(f"{errors} differing or extra records and {len(expected)} missing")
    print(f"Matched all {len(rows)} records on T0, T1, T2, tx, rx and entries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Replay the finite comparison directly with the two included allocators.\n\nFrom the project root run python -B outputs/research/boundary/independent.py\nAdd --replay-only to omit the final comparison with the compressed logs.\nRequires only Python 3.10+ and the included trees. No scheduler is imported."
    )
    parser.add_argument("--replay-only", action="store_true", help="skip reading saved logs")
    args = parser.parse_args()
    rows = {
        (label, cfg, slots): replay(label, *cfg, slots)
        for label, cfg, slots in product(STARTS, CONFIGS, product(R, repeat=3))
    }
    assert len(rows) == 3888
    print(f"{len(rows)} missions completed. All service times observed.")
    bounds(rows)
    sys.stdout.flush()
    if not args.replay_only:
        compare(rows)

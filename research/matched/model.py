from __future__ import annotations
from collections import Counter, deque
from dataclasses import dataclass
from inspect import getfile
from pathlib import Path
import random
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]


for name in (
    "algorithms/base.py",
    "core/types.py",
    "comms/message.py",
    "generate_scenarios.py",
    "config.py",
):
    a = ROOT / "validation_cv/upstream/known_visit_sim" / name
    b = ROOT / "validation_bundle/known_visit_sim" / name
    assert a.read_bytes() == b.read_bytes(), name
sys.path.insert(0, str(ROOT / "validation_bundle"))
from validation_bundle.bundle_run import grid as bundle
from validation_cv import grid as single

for cls, folder in (
    (single.CBAAAllocator, "validation_cv/upstream"),
    (bundle.ACBBAAllocator, "validation_bundle"),
):
    assert Path(getfile(cls)).resolve().is_relative_to(ROOT / folder)

N = P = 6
G = 19
M = 10
F = 4
H = 31
RULES = ("reserve", "arrival", "cbaa", "acbba")
ARMS = ("ideal", "order", "separate", "slip", "fifo", "combined", "release")
LAYOUTS = ("compact", "dispersed")
SLOTS = ("sync", "even")
IDS = single.IDS
assert bundle.IDS == IDS
HEADER = single.HEADER
CLAIM = struct.Struct("<BBH16x")
SIZE = HEADER.size + 70 * CLAIM.size
assert HEADER.size == 6 and CLAIM.size == single.ENTRY.size == bundle.ENTRY.size == 20
ALL = tuple((x, y) for x in range(G) for y in range(G))
CENTER = tuple((x, y) for x in range(8, 11) for y in range(8, 11))
ID = tuple(range(N))


def scenario(seed):
    def rng(key):
        return random.Random(101 * seed + key)

    r = rng(1)
    while True:
        tasks = tuple(r.sample(ALL, M))
        free = [c for c in CENTER if c not in tasks]
        if len(free) >= N:
            break
    starts = (
        tuple(rng(2).sample(free, N)),
        tuple(rng(3).sample([c for c in ALL if c not in tasks], N)),
    )
    ranks = tuple(rng(4).sample(ID, N))
    slips = [[0] * N]
    r = rng(5)
    for k in range(1, F):
        slips.append([min(1, max(-1, d + r.choice((-1, 0, 1)))) for d in slips[-1]])

    def priorities(key):
        r = rng(key)
        return [tuple(r.sample(ID, N)) for _ in range(H)]

    return dict(
        tasks=tasks,
        starts=starts,
        ranks=ranks,
        slips=slips,
        order=tuple(rng(6).sample(ID, N)),
        queue=priorities(7),
        motion=priorities(8),
    )


def times(s, mode, r, arm):
    assert mode in SLOTS and arm in ARMS and r in ID
    off = s["ranks"] if mode == "even" else (0,) * N
    slip = arm in ("slip", "fifo", "combined")
    return tuple(
        tuple(k * P + (off[i] + r) % P + (s["slips"][k][i] if slip else 0) for k in range(F))
        for i in ID
    )


def distance(p, c):
    return abs(c[0] - p[0]) + abs(c[1] - p[1])


class Agent:
    def __init__(self, i, start, available, rule):
        self.i = i
        self.rule = rule
        self.done = set()
        self.anchor = start
        self.goal = None
        self.best = {}
        self.pos = start
        self.active = set(available)
        self.auc = rule in ("cbaa", "acbba")
        if self.auc:
            self.impl = single if rule == "cbaa" else bundle
            self.robot = self.impl.Robot(IDS[i], start, self.active)
            self.handle = getattr(self.robot.allocator, "handle_" + rule + "_message")

    def complete(self, cells):
        self.done.update(cells)
        if self.auc:
            self.robot.mark_done(cells)
        else:
            self.active.difference_update(cells)

    def release(self, new):
        self.active.update(new)
        if self.auc:
            self.robot.searched.difference_update(new)
            self.robot.target_p.update(dict.fromkeys(new, 1.0))
            self.robot.allocator.on_task_set_changed(self.robot)
        if self.pos in new:
            self.complete({self.pos})
            self.anchor = self.pos

    def read(self, arrivals):
        for src, _, mask, _ in arrivals:
            if src != self.i:
                self.complete(mask)
        for src, _, _, updates in arrivals:
            if src == self.i:
                continue
            if self.auc:
                for item in updates:
                    self.handle(self.robot, item)
            else:
                for c, claim in updates:
                    if c in self.active and (c not in self.best or claim < self.best[c]):
                        self.best[c] = claim

    def decide(self, t):
        if self.auc:
            self.goal = self.robot.decide()
        elif self.goal not in self.active or self.best[self.goal][1] != self.i:
            eligible = self.active - self.best.keys()
            self.goal = min(eligible, key=lambda c: (distance(self.anchor, c), c), default=None)
            if self.goal is not None:
                key = t + (distance(self.pos, self.goal) if self.rule == "arrival" else 0)
                self.best[self.goal] = (key, self.i)
        return self.goal

    def move(self, pos, available):
        if pos == self.pos:
            return
        self.pos = pos
        if self.auc:
            self.robot.pos = pos
            self.robot.searched.add(pos)
        if pos in available:
            self.complete({pos})
            self.anchor = pos

    def emit(self, t, tasks):
        mask = sum(1 << k for k, c in enumerate(tasks) if c in self.done)
        if self.auc:
            data = self.robot.buffer
        else:
            data = [] if self.goal is None else [(self.goal, self.best[self.goal])]
        assert len(data) <= 70
        packet = bytearray(SIZE)
        HEADER.pack_into(packet, 0, self.i, len(data), t, mask)
        for j, item in enumerate(data):
            ptr = HEADER.size + j * 20
            if not self.auc:
                c, (v, ident) = item
                CLAIM.pack_into(packet, ptr, tasks.index(c), ident, v)
            elif self.rule == "cbaa":
                a, b = item["winner"], item.get("released_winner")
                single.ENTRY.pack_into(
                    packet,
                    ptr,
                    item["x"],
                    item["y"],
                    255 if a is None else int(a),
                    item["bid"],
                    255 if b is None else int(b),
                    item.get("released_bid", 0.0),
                )
            else:
                route = sum(
                    (tasks.index((c["x"], c["y"])) + 1) << (4 * k)
                    for k, c in enumerate(item.get("bundle_cells", []))
                )
                win = item["winner"]
                bundle.ENTRY.pack_into(
                    packet,
                    ptr,
                    tasks.index((item["x"], item["y"])),
                    255 if win is None else int(win),
                    item["bid"],
                    item["timestamp"],
                    route,
                )
        p = bytes(packet)
        assert decode(p, tasks, self.rule) == (self.i, t, self.done, data)
        data.clear()
        return p


def decode(p, tasks, rule):
    src, n, t, bits = HEADER.unpack_from(p)
    assert len(p) == SIZE and n <= 70
    if rule in ("cbaa", "acbba"):
        module = single if rule == "cbaa" else bundle
        first = bytearray(p[: module.SIZE])
        first[1] = min(n, 60)
        sender, tick, mask, data = module.decode(bytes(first), tasks)
        if n > 60:
            second = bytearray(module.SIZE)
            HEADER.pack_into(second, 0, src, n - 60, t, bits)
            second[6:206] = p[module.SIZE :]
            data.extend(module.decode(bytes(second), tasks)[3])
        return sender, tick, mask, data
    mask = {c for j, c in enumerate(tasks) if bits & (1 << j)}
    data = []
    if n:
        assert n == 1
        idx, ident, v = CLAIM.unpack_from(p, 6)
        assert ident == src
        data = [(tasks[idx], (v, ident))]
    return src, t, mask, data


def moves(positions, goals, priority, exclude):
    intended = [single.step(x, y) for x, y in zip(positions, goals)]
    if not exclude:
        return intended, 0
    occupied = set(positions)
    assert len(occupied) == N
    out = list(positions)
    stops = 0
    for i in priority:
        if goals[i] is None:
            continue
        if intended[i] in occupied:
            stops += 1
        else:
            out[i] = intended[i]
            occupied.add(intended[i])
    assert len(set(out)) == N
    return out, stops


def trial(s, layout, rule, arm, mode, r, blind=False, trace=None):
    assert rule in RULES
    tasks = s["tasks"]
    slots = times(s, mode, r, arm)
    positions = s["starts"][LAYOUTS.index(layout)]
    active = set(tasks[:5] if arm == "release" else tasks)
    released = set(tasks) - active
    first = {}
    robots = [Agent(i, positions[i], active, rule) for i in ID]
    fifo = arm in ("fifo", "combined")
    exclude = arm in ("separate", "combined")
    order = s["order"] if arm == "order" else ID
    backlog = deque()
    due = []
    receipts = [[0] * N for _ in ID]
    history = [[] for _ in ID]
    entries = offered = distance_sum = conflicts = stops = latency = area = maxlag = 0
    for t in range(H):
        if t == 12 and released:
            active.update(released)
            for a in robots:
                a.release(released)
                if a.pos in released:
                    first[a.pos] = t
        area += len(active) - len(first)
        incoming = [decode(p, tasks, rule) for p in due]
        for i, stamp, _, _ in incoming:
            assert stamp in slots[i] and stamp < t
            history[i].append((stamp, t))
            latency += t - stamp
            maxlag = max(maxlag, t - stamp)
            for j in ID:
                receipts[i][j] += int(i != j)
        if not blind and incoming:
            for a in robots:
                a.read(incoming)
        goals = [a.decide(t) for a in robots]
        counts = Counter(c for c in goals if c is not None)
        conflicts += sum(counts.values()) - len(counts)
        for i in s["queue"][t] if fifo else order:
            if t in slots[i]:
                p = robots[i].emit(t, tasks)
                entries += p[1]
                offered += 1
                backlog.append(p)
        due = [backlog.popleft() for _ in range(min(1, len(backlog)) if fifo else len(backlog))]
        out, blocked = moves(positions, goals, s["motion"][t], exclude)
        if trace is not None:
            trace.append((t, tuple(positions), tuple(goals), frozenset(first)))
        stops += blocked
        for a, q in zip(robots, out):
            if a.pos != q:
                a.move(q, active)
                distance_sum += 1
                if q in active:
                    first.setdefault(q, t + 1)
        positions = out
    assert offered == N * F and not due and not backlog
    assert all(receipts[i][j] == (0 if i == j else F) for i in ID for j in ID)
    assert area == sum(first.get(c, H) - (12 if c in released else 0) for c in tasks)
    if not fifo:
        assert all(history[i] == [(t, t + 1) for t in slots[i]] for i in ID)
    return dict(
        area=area,
        exposure=H * M - 12 * len(released),
        completed=len(first),
        distance=distance_sum,
        overlap=conflicts,
        blocked=stops,
        entries=entries,
        tx=offered,
        rx=sum(map(sum, receipts)),
        lag=latency,
        peak=maxlag,
    )

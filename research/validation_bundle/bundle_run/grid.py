from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import struct
from inspect import getfile

from known_visit_sim.algorithms.ACBBA import ACBBAAllocator
from known_visit_sim.config import edge_even_start_positions, generate_robot_ids
from known_visit_sim.generate_scenarios import generate

ROOT = Path(__file__).resolve().parents[1]
for dependency in (ACBBAAllocator, generate, generate_robot_ids):
    if not Path(getfile(dependency)).resolve().is_relative_to(ROOT / "known_visit_sim"):
        raise ImportError("The benchmark must load from the included source tree")

N = PERIOD = 6
GRID, TASKS = 19, 10
IDS = tuple(generate_robot_ids(N))
EDGE = tuple(edge_even_start_positions(GRID, list(IDS)).values())
STARTS = {"edge": EDGE, "depot": (EDGE[2],) * N}
Cell = tuple[int, int]
HEADER = struct.Struct("<BBHH")
ENTRY = struct.Struct("<BBddH")
SIZE = HEADER.size + PERIOD * TASKS * ENTRY.size


def layouts(count, seed):
    return generate(GRID, count, TASKS, N, seed)


def phases(mode, rotation, offsets):
    if mode not in ("sync", "even") or sorted(offsets) != list(range(N)):
        raise ValueError("Expected a schedule and a permutation of all six offsets")
    return tuple((rotation + (i if mode == "even" else 0)) % PERIOD for i in offsets)


@dataclass
class Robot:
    rid: str
    pos: Cell
    active_tasks: set[Cell]
    grid_size: int = GRID
    current_goal: Cell | None = None
    searched: set[Cell] = field(default_factory=set)
    allocator: ACBBAAllocator = field(default_factory=ACBBAAllocator)
    buffer: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self.target_p = dict.fromkeys(self.active_tasks, 1.0)
        self.allocator.initialize(self)

    def mark_done(self, cells):
        if not self.active_tasks.isdisjoint(cells):
            self.active_tasks.difference_update(cells)
            self.current_goal = None
            self.allocator.on_task_set_changed(self)

    def decide(self):
        self.current_goal = self.allocator.choose_goal(self).goal
        if self.current_goal is not None:
            assert self.current_goal in self.active_tasks and self.current_goal != self.pos
        path = self.acbba_path
        assert len(path) == len(set(path)) <= self.allocator.BUNDLE_SIZE == 3
        assert self.current_goal == (path[0] if path else None)
        assert all(
            c in self.active_tasks and self.acbba_winner_by_cell[c] == self.rid for c in path
        )

        self.buffer.extend(self.allocator.build_acbba_messages(self))
        return self.current_goal


def encode(robot, targets, tick):
    assert len(robot.buffer) <= PERIOD * len(targets)
    packet = bytearray(SIZE)
    mask = sum(1 << i for i, c in enumerate(targets) if c not in robot.active_tasks)
    HEADER.pack_into(packet, 0, int(robot.rid), len(robot.buffer), tick, mask)
    for i, item in enumerate(robot.buffer):
        assert item["sender"] == robot.rid and item["type"] == "acbba_entry"

        route = sum(
            (targets.index((c["x"], c["y"])) + 1) << (4 * k)
            for k, c in enumerate(item.get("bundle_cells", []))
        )
        cell = targets.index((item["x"], item["y"]))
        winner = 255 if item["winner"] is None else int(item["winner"])
        ENTRY.pack_into(
            packet,
            HEADER.size + i * ENTRY.size,
            cell,
            winner,
            item["bid"],
            item["timestamp"],
            route,
        )
    expected = (int(robot.rid), tick, set(targets) - robot.active_tasks, robot.buffer)
    assert decode(packet, targets) == expected
    robot.buffer.clear()
    return bytes(packet)


def decode(packet, targets):
    assert len(packet) == SIZE
    sender, count, tick, mask = HEADER.unpack_from(packet)
    completed = {c for i, c in enumerate(targets) if mask & (1 << i)}
    entries = []
    for i in range(count):
        idx, winner, bid, timestamp, route = ENTRY.unpack_from(
            packet, HEADER.size + i * ENTRY.size
        )
        x, y = targets[idx]
        item = dict(
            type="acbba_entry",
            sender=IDS[sender],
            x=x,
            y=y,
            winner=None if winner == 255 else IDS[winner],
            bid=bid,
            timestamp=timestamp,
        )
        if route:
            path = []
            while route:
                path.append(targets[(route & 15) - 1])
                route >>= 4
            item.update(
                order=path.index((x, y)),
                bundle_size=len(path),
                bundle_cells=[dict(x=a, y=b) for a, b in path],
            )
        entries.append(item)
    return sender, tick, completed, entries


def step(pos, goal):
    if goal is None:
        return pos
    x, y = pos
    a, b = goal
    if x != a:
        return x + (1 if a > x else -1), y
    return x, y + (1 if b > y else -1)


def simulate(targets, starts, slots, horizon, *, read_packets=True, trace=None):

    assert len(starts) == len(slots) == N and 0 < len(targets) <= TASKS
    assert (horizon - 1) % PERIOD == 0 and horizon > 1
    assert len(set(targets)) == len(targets) and set(targets).isdisjoint(starts)
    assert all(0 <= x < GRID and 0 <= y < GRID for x, y in [*targets, *starts])
    robots = [Robot(rid, pos, set(targets)) for rid, pos in zip(IDS, starts)]
    last = [[None] * N for _ in robots]
    age = [[] for _ in robots]
    delivered = [[0] * N for _ in robots]
    first = {}
    packets = []
    area = duplicates = distance = goal_overlap = broadcasts = deltas = 0
    for t in range(horizon):
        area += len(targets) - len(first)
        incoming = [decode(p, targets) for p in packets]
        for j, r in enumerate(robots):
            for i, stamp, mask, entries in incoming:
                if i == j:
                    continue
                assert stamp == t - 1 and stamp % PERIOD == slots[i]
                last[j][i] = stamp
                delivered[j][i] += 1
                if read_packets:
                    r.mark_done(mask)
            if read_packets:
                for i, _, _, entries in incoming:
                    if i != j:
                        for item in entries:
                            r.allocator.handle_acbba_message(r, item)
        for i in range(N):
            stamps = {last[j][i] for j in range(N) if i != j}
            assert len(stamps) == 1
            stamp = stamps.pop()
            age[i].append(-1 if stamp is None else t - stamp)

        goals = [r.decide() for r in robots]
        counts = Counter(c for c in goals if c is not None)
        goal_overlap += sum(counts.values()) - len(counts)
        packets = []
        if t < horizon - 1:
            for i, r in enumerate(robots):
                if slots[i] == t % PERIOD:
                    deltas += len(r.buffer)
                    packets.append(encode(r, targets, t))
                    broadcasts += 1
        if trace is not None:
            trace.append((t, tuple(r.pos for r in robots), tuple(goals), frozenset(first)))

        for r, goal in zip(robots, goals):
            if goal is None:
                continue
            r.pos = step(r.pos, goal)
            distance += 1
            r.searched.add(r.pos)
            if r.pos in targets:
                r.mark_done({r.pos})
                if r.pos in first:
                    duplicates += 1
                else:
                    first[r.pos] = t + 1
    assert area == sum(first.get(c, horizon) for c in targets)
    assert all(
        delivered[j][i] == (0 if i == j else (horizon - 1) // PERIOD)
        for j in range(N)
        for i in range(N)
    )
    assert broadcasts == N * ((horizon - 1) // PERIOD)
    return dict(
        loss=area / (horizon * len(targets)),
        completion=len(first) / len(targets),
        duplicates=duplicates,
        distance=distance,
        goal_overlap=goal_overlap,
        area=area,
        completed=len(first),
        broadcasts=broadcasts,
        deliveries=sum(map(sum, delivered)),
        deltas=deltas,
    ), age

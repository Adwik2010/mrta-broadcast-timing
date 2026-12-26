from dataclasses import dataclass, asdict
import time
import numpy as np
from numba import njit

POLICIES = ("auction", "direct", "reserve", "greedy", "blind", "moving", "rebid", "eta")
SCHEDULES = ("sync", "random", "even", "jitter", "adaptive", "load", "conflict", "redraw")
LINKS = ("ideal", "fifo", "buffer")
GATES = ("live", "sample", "release", "both")
METRICS = (
    "loss",
    "completion",
    "success",
    "restricted_time",
    "distance",
    "duplicate_time",
    "stale_time",
    "duplicate_visits",
    "changes",
    "assignments",
    "last_conflict",
    "work_fairness",
    "offered",
    "served",
    "overflow",
    "copies",
    "erased",
    "late",
    "delivered",
    "useful_time_copies",
    "pdr",
    "delay",
    "waited",
    "age",
    "peak_age",
    "max_age",
    "zero_links",
    "offered_bytes",
    "received_bytes",
    "initial_excess",
    "initial_multi",
    "initial_hold",
    "withdrawals",
    "switches",
    "within_frame",
    "service_share_min",
    "loser_ticks",
    "initial_gaps",
)
BYTES = 1024


@dataclass(frozen=True)
class Case:
    seed: int = 0
    n: int = 10
    density: int = 2
    period: int = 8
    horizon: int = 96
    layout: str = "depot"
    policy: str = "auction"
    schedule: str = "sync"
    rotation: int = 0
    channel: str = "ideal"
    loss_p: float = 0.0
    rho: float = 0.0
    gate: str = "live"
    reaction: int = 1
    speed_var: float = 0.0
    capacity: int = 0
    qmax: int = 0
    radius: float = 0.0


def scenario(c):

    n, m, P, H = c.n, c.n * c.density, c.period, c.horizon
    assert 1 < n <= 64 and 1 <= m <= 250 and H % P == 0 and H <= 500 and 0 < P <= 64
    assert c.layout in ("depot", "uniform", "cluster", "edge", "shared")
    assert c.gate == "live" or (c.channel == "ideal" and not c.loss_p and not c.radius)
    assert 0 <= c.loss_p <= 1 and 0 <= c.rho <= 1 and 0 <= c.speed_var < 1
    assert 0 <= c.rotation < P and c.reaction >= 1

    def rng(k):
        return np.random.default_rng([c.seed, k])

    size = 12 * np.sqrt(n)
    loc = rng(1).random((n, 2))
    x = rng(2).random((m, 2))
    if c.layout == "depot":
        loc = (loc - 0.5) * 0.12 + 0.5
    if c.layout == "shared":
        loc[:] = 0.5
    if c.layout == "edge":
        loc[:, 0] = 0
    if c.layout == "cluster":
        centers = rng(3).uniform(0.12, 0.88, (4, 2))
        x = np.clip(centers[np.arange(m) % 4] + (x - 0.5) * 0.2, 0, 1)
    loc *= size
    x *= size
    speed = 1 + c.speed_var * rng(4).uniform(-1, 1, n)
    decide = rng(5).integers(c.reaction, size=n)
    rank = rng(6).permutation(n)
    f = H // P
    phase = rng(7).integers(P, size=(f, n))
    if c.schedule == "sync":
        phase[:] = 0
    elif c.schedule == "even":
        phase[:] = rank * P // n
    elif c.schedule == "jitter":
        phase[1:] = phase[0] + rng(8).integers(-(P // 4), P // 4 + 1, (f - 1, n))
    elif c.schedule != "redraw":
        phase[:] = phase[0]
    phase = (phase + c.rotation) % P
    coin = rng(9).random((f, n, 2))
    order = rng(10).random((f, n)).argsort(axis=1)

    er = rng(11).random((f, n, n)) < c.loss_p
    if c.rho:
        persist = rng(12).random((f, n, n)) < c.rho
        for k in range(1, f):
            er[k] = np.where(persist[k], er[k - 1], er[k])
    return loc, x, speed, decide, phase, coin, order, er


@njit(cache=True)
def adjust(ph, k, P, coin, timestamps, rival, mode, t):

    n = ph.shape[1]
    changes = 0
    score = np.zeros(P, np.int64)
    for i in range(n):
        old = ph[k - 1, i]
        ph[k, i] = old
        if coin[k, i, 0] >= 0.35:
            continue
        score[:] = 0
        for j in range(n):
            ts = timestamps[i, j]
            if j == i or ts < 0 or t - ts > 2 * P:
                continue
            p = ts % P
            if mode != 6:
                score[p] += 1 + n * P
            if mode != 5 and t - rival[i, j] <= 2 * P:
                for s in range(P):
                    a = abs(s - p)
                    score[s] += P // 2 - min(a, P - a)
        low = score.min()
        if score[old] <= low:
            continue
        u = int(coin[k, i, 1] * np.sum(score == low))
        for p in range(P):
            if score[p] == low:
                if u == 0:
                    ph[k, i] = p
                    changes += 1
                    break
                u -= 1
    return changes


@njit(cache=True)
def apply_packet(i, j, gen, buf, bid, peer_stamp, seen_conflict, policy, goal, now, advert):

    if gen <= peer_stamp[i, j]:
        return
    peer_stamp[i, j] = gen
    if policy == 4:
        return
    if goal[i] != -1 and goal[i] == advert:
        seen_conflict[i, j] = now
    for a in range(len(buf)):
        if buf[a] > bid[i, a]:
            bid[i, a] = buf[a]


@njit(cache=True)
def choose(i, policy, anchor, tasks, bid, t, eta=False):

    best = -1
    best_d = 1.0e30
    val = 0
    for a in range(len(tasks)):
        prev = bid[i, a]
        if prev == 2147483647 or (policy >= 2 and prev > 0):
            continue
        d = np.sqrt((anchor[i, 0] - tasks[a, 0]) ** 2 + (anchor[i, 1] - tasks[a, 1]) ** 2)

        candidate = (20000000 - int(d * 10000 + 0.5)) * 64 + 63 - i
        if eta:
            candidate -= t * 10000 * 64
        if policy == 2:
            candidate = (1000 - t) * 64 + 63 - i
        if candidate <= prev:
            continue
        if d < best_d:
            best = a
            best_d = d
            val = candidate
    return best, val


@njit(cache=True)
def kernel(
    pos,
    tasks,
    speed,
    decide,
    ph,
    coin,
    order,
    erasures,
    P,
    H,
    policy,
    mode,
    capacity,
    qmax,
    gate,
    reaction,
    radius,
    trace,
):
    n = len(pos)
    m = len(tasks)
    frames = H // P
    DONE = 2147483647
    bids = np.zeros((n, m), np.int32)
    anchor = pos.copy()
    goals = np.full(n, -1, np.int64)
    myval = np.zeros(n, np.int64)
    finished = np.zeros(m, np.bool_)
    credit = np.zeros(n, np.float64)
    peer = np.full((n, n), -1, np.int64)
    rivals = np.full((n, n), -10000, np.int64)
    peak = np.zeros((n, n), np.int64)
    service = np.zeros(n, np.int64)
    arrived = np.zeros((n, n), np.int64)
    targets = np.zeros(m, np.int64)
    init_goal = np.full(n, -1, np.int64)
    init_live = np.ones(n, np.bool_)
    init_loser = np.zeros(n, np.bool_)
    loser_ticks = near = 0
    packets = np.zeros((frames * n, m), np.int32)
    advert = np.full(frames * n, -1, np.int64)
    sent = np.zeros(frames * n, np.int64)
    snapshot = np.zeros(frames * n, np.int64)
    emitpos = np.zeros((frames * n, 2))
    queue = np.zeros(frames * n, np.int64)
    out = np.empty(frames * n, np.int64)
    when = np.empty(frames * n, np.int64)
    first = tail = count = delidx = 0
    done = integral = dups = stale = dupe_visits = changes = assignments = 0
    overflow = erased = delivered = early = delay = waited = age = 0
    initial = multi = hold = release = swaps = within = 0
    last_conflict = 0
    time_to_all = H
    travel = 0.0
    oldgoal = np.full(n, -1, np.int64)
    coords = np.zeros((H + 1 if trace else 1, n, 2))
    decisions = np.full((H if trace else 1, n), -1, np.int64)
    if trace:
        coords[0] = pos
    auction = policy in (0, 5, 6, 7)
    base = 0 if auction else policy
    for t in range(H + 1):
        while delidx < count and when[delidx] <= t:
            idx = out[delidx]
            delidx += 1
            j = idx % n
            for i in range(n):
                if i == j:
                    continue
                if erasures[idx // n, j, i] or (
                    radius > 0
                    and (pos[i, 0] - emitpos[idx, 0]) ** 2 + (pos[i, 1] - emitpos[idx, 1]) ** 2
                    > radius**2
                ):
                    erased += 1
                    continue
                delivered += 1
                if t < H:
                    early += 1
                arrived[i, j] += 1
                delay += t - sent[idx]
                if t - sent[idx] > 1:
                    waited += 1
                apply_packet(
                    i,
                    j,
                    snapshot[idx],
                    packets[idx],
                    bids,
                    peer,
                    rivals,
                    policy,
                    goals,
                    t,
                    advert[idx],
                )
        if t > 0:
            for i in range(n):
                for j in range(n):
                    if i != j:
                        a = t - max(0, peer[i, j])
                        age += a
                        if a > peak[i, j]:
                            peak[i, j] = a
        if t == H:
            break
        k = t // P
        slot = t % P
        if slot == 0 and k > 0 and 4 <= mode <= 6:
            swaps += adjust(ph, k, P, coin, peer, rivals, mode, t)
        integral += m - done
        targets[:] = 0
        for i in range(n):
            prev = goals[i]
            if policy == 5 and prev >= 0:
                dx = tasks[prev, 0] - pos[i, 0]
                dy = tasks[prev, 1] - pos[i, 1]
                d = np.sqrt(dx * dx + dy * dy)
                myval[i] = (20000000 - int(d * 10000 + 0.5)) * 64 + 63 - i
                bids[i, prev] = max(bids[i, prev], myval[i])
            if t == 0 or t % reaction == decide[i]:
                if prev != -1 and bids[i, prev] > myval[i]:
                    goals[i] = -1
                if goals[i] < 0:
                    a, v = choose(
                        i, base, pos if policy >= 5 else anchor, tasks, bids, t, policy == 7
                    )
                    if a >= 0:
                        goals[i] = a
                        if base <= 2:
                            bids[i, a] = v
                        myval[i] = v
                        assignments += 1
                        if prev != -1 and a != prev:
                            changes += 1
                        if prev != -1 and a != prev and slot > 0 and ph[k, i] >= slot:
                            within += 1
            a = goals[i]
            if trace:
                decisions[t, i] = a
            if a >= 0:
                targets[a] += 1
                if finished[a]:
                    stale += 1
            if t == 0:
                init_goal[i] = a
            if a != init_goal[i]:
                init_live[i] = False
            if init_live[i] and a >= 0:
                hold += 1
            if oldgoal[i] >= 0 and a != oldgoal[i] and prev != -1:
                release += 1
            oldgoal[i] = a
        conflict = 0
        for a in range(m):
            conflict += max(0, targets[a] - 1)
            if t == 0 and targets[a] >= 3:
                multi += targets[a] - 2
        if t == 0:
            initial = conflict
            for i in range(n):
                top = myval[i]
                for j in range(n):
                    if goals[j] == goals[i]:
                        top = max(top, myval[j])
                if top > myval[i]:
                    init_loser[i] = True
                    if top // 64 - myval[i] // 64 < 10000:
                        near += 1
        for i in range(n):
            if init_live[i] and init_loser[i]:
                loser_ticks += 1
        if conflict > 0:
            last_conflict = t + 1
        dups += conflict

        for j in range(n):
            if slot == 0 if gate == 1 or gate == 3 else ph[k, j] == slot:
                idx = k * n + j
                snapshot[idx] = t
                advert[idx] = goals[j] if base <= 2 else -1
                for a in range(m):
                    v = bids[j, a]
                    if auction or v == DONE or (policy <= 2 and goals[j] == a):
                        packets[idx, a] = v

        for j in order[k]:
            if ph[k, j] != slot:
                continue
            idx = k * n + j
            sent[idx] = t
            emitpos[idx, 0] = pos[j, 0]
            emitpos[idx, 1] = pos[j, 1]
            if tail - first < qmax:
                queue[tail] = idx
                tail += 1
            else:
                overflow += 1
        for _ in range(min(tail - first, capacity)):
            idx = queue[first]
            first += 1
            out[count] = idx
            service[idx % n] += 1
            when[count] = (k + 1) * P if gate >= 2 else t + 1
            count += 1

        targets[:] = 0
        for i in range(n):
            a = goals[i]
            if a < 0:
                continue
            dx = tasks[a, 0] - pos[i, 0]
            dy = tasks[a, 1] - pos[i, 1]
            d = np.sqrt(dx * dx + dy * dy)
            travel += min(speed[i], d)
            if d <= speed[i]:
                pos[i, 0] = tasks[a, 0]
                pos[i, 1] = tasks[a, 1]
                anchor[i, 0] = pos[i, 0]
                anchor[i, 1] = pos[i, 1]
                bids[i, a] = DONE
                goals[i] = -1
                targets[a] += 1
            else:
                pos[i, 0] += speed[i] * dx / d
                pos[i, 1] += speed[i] * dy / d
        for a in range(m):
            if targets[a]:
                if not finished[a]:
                    for i in range(n):
                        if oldgoal[i] == a and goals[i] < 0:
                            credit[i] += 1.0 / targets[a]
                    done += 1
                    if done == m:
                        time_to_all = t + 1
                    finished[a] = True
                    dupe_visits += targets[a] - 1
                else:
                    dupe_visits += targets[a]
        if trace:
            coords[t + 1] = pos
    late = tail - first
    offered = n * frames
    links = n * (n - 1)
    assert count + overflow + late == offered and delidx == count
    assert delivered + erased == count * (n - 1)
    assert abs(credit.sum() - done) < 1.0e-6
    result = np.array(
        [
            integral / (H * m),
            done / m,
            1.0 if done == m else 0.0,
            float(time_to_all),
            travel,
            float(dups),
            float(stale),
            float(dupe_visits),
            float(changes),
            float(assignments),
            float(last_conflict),
            done**2 / (n * max(1.0e-12, np.dot(credit, credit))),
            float(offered),
            float(count),
            float(overflow),
            float(offered * (n - 1)),
            float(erased),
            float(late),
            float(delivered),
            float(early),
            delivered / (offered * (n - 1)),
            delay / delivered if delivered else np.nan,
            float(waited),
            age / (links * H),
            peak.sum() / links,
            float(peak.max()),
            float((arrived == 0).sum() - n),
            float(BYTES * offered),
            float(BYTES * delivered),
            float(initial),
            float(multi),
            float(hold),
            float(release),
            float(swaps),
            float(within),
            service.min() / frames,
            float(loser_ticks),
            float(near),
        ]
    )
    return result, coords, decisions, ph, arrived, peak


def simulate(c, trace=False):
    args = scenario(c)
    cap = c.n if c.channel == "ideal" else c.capacity or (c.n + c.period - 1) // c.period
    q = c.n * c.horizon // c.period if c.channel != "buffer" else c.qmax or 2 * cap
    assert c.channel in LINKS and 0 < cap and 0 < q
    start = time.perf_counter_ns()
    r = kernel(
        *args,
        c.period,
        c.horizon,
        POLICIES.index(c.policy),
        SCHEDULES.index(c.schedule),
        cap,
        q,
        GATES.index(c.gate),
        c.reaction,
        c.radius,
        trace,
    )
    runtime = (time.perf_counter_ns() - start) / 1e6
    row = {**asdict(c), **dict(zip(METRICS, r[0], strict=True)), "cpu_ms": runtime}
    return (row, *r[1:]) if trace else row

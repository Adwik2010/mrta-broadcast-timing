import argparse, csv, gzip, io, os, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, product

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from boundary.independent import (
    R,
    CONFIGS,
    GROUPS,
    STARTS,
    TARGETS,
    Robot,
    ACBBAAllocator,
    packet,
    decode,
)

assert __debug__
LABELS = tuple(permutations(R))
MODES = ("all", "latest", "mask")
SLOTS = tuple(product(R, repeat=3))
HEADER = "id relabel mode rule xfirst order phases T0 T1 T2 tx rx entries generated".split()


def digits(seq):
    return "".join(map(str, seq))


def keep(items, mode):
    if mode == "mask":
        return []
    if mode == "latest":
        last = {(e["x"], e["y"]): i for i, e in enumerate(items)}
        return [items[k] for k in sorted(last.values())]
    assert mode == "all"
    return items


def trial(start, algorithm, axis, order, slots, mode):
    team = [Robot(i, start[i], algorithm) for i in R]
    bundle = algorithm is ACBBAAllocator
    arrivals = {}
    sent = rx = entries = generated = 0
    visits = {}
    for t in range(25):
        inbox = [decode(arrivals[i], bundle) for i in order if i in arrivals]
        arrivals = {}
        for j, a in enumerate(team):
            for i, issued, done, items in inbox:
                if i != j:
                    assert issued == t - 1
                    rx += 1
                    a.complete(done)
            for i, _, _, items in inbox:
                if i != j:
                    for e in items:
                        a.receive(a, e)
        for j, a in enumerate(team):
            a.current_goal = a.allocator.choose_goal(a).goal
            a.outbox.extend(a.build(a))
            if t < 24 and slots[j] == t % 3:
                generated += len(a.outbox)
                assert len(a.outbox) <= 9
                a.outbox = keep(a.outbox, mode)
                sent += 1
                entries += len(a.outbox)
                arrivals[j] = packet(j, t, a, bundle)
        for a in team:
            a.move(axis)
            if a.pos in TARGETS:
                visits.setdefault(a.pos, t + 1)
    assert sent == 24 and rx == 48 and entries <= generated
    return *(visits.get(c, 0) for c in TARGETS), sent, rx, entries, generated


def write(p, raw):
    if p.exists():
        assert gzip.decompress(p.read_bytes()) == raw, p
    else:
        tmp = p.with_suffix(".part")
        tmp.write_bytes(gzip.compress(raw, mtime=0))
        os.replace(tmp, p)


def block(opts):
    out, label, perm = opts
    start = [STARTS[label][i] for i in perm]
    table = io.StringIO()
    w = csv.writer(table, lineterminator="\n")
    w.writerow(HEADER)
    for (alg, axis, order), slots, mode in product(CONFIGS, SLOTS, MODES):
        result = trial(start, alg, axis, order, slots, mode)
        w.writerow(
            [
                label,
                digits(perm),
                mode,
                alg.name,
                int(axis == "x"),
                digits(order),
                digits(slots),
                *result,
            ]
        )
    path = out / f"{label:03}_{digits(perm)}.csv.gz"
    write(path, table.getvalue().encode())
    return path.name


def collect(out):
    cost = {}
    incomplete = 0
    for label in STARTS:
        with gzip.open(
            HERE.parent / "boundary" / "robust_data" / f"r{label:03}.csv.gz", "rt"
        ) as f:
            base = {
                (r["rule"], r["xfirst"], r["order"], r["phases"]): r for r in csv.DictReader(f)
            }
        assert len(base) == 648
        for perm in LABELS:
            with gzip.open(out / f"{label:03}_{digits(perm)}.csv.gz", "rt") as f:
                for r in csv.DictReader(f):
                    assert int(r["id"]) == label and r["relabel"] == digits(perm)
                    mode = r["mode"]
                    i = (r["rule"], r["xfirst"], r["order"], r["phases"])
                    assert i in base and mode in MODES and r["tx"] == "24" and r["rx"] == "48"
                    if mode == "all" and perm == LABELS[0]:
                        assert all(base[i][k] == r[k] for k in HEADER[7:-1])
                    if mode == "mask":
                        assert r["entries"] == "0"
                    t = list(map(int, (r["T0"], r["T1"], r["T2"])))
                    incomplete += 0 in t
                    k = (label, perm, mode, *i)
                    assert k not in cost
                    cost[k] = sum(v or 25 for v in t)
    assert len(cost) == 69984
    print("Records", len(cost), "incomplete", incomplete, "identity rows matched", 3888)
    with (
        (out / "columns.csv").open("w", newline="") as f,
        (out / "extrema.csv").open("w", newline="") as g,
    ):
        full = csv.writer(f, lineterminator="\n")
        small = csv.writer(g, lineterminator="\n")
        full.writerow("mode relabel group rule xfirst order u v sum denominator".split())
        small.writerow("mode relabel group min max denominator positive zero negative".split())
        for mode, perm, group in product(MODES, (*LABELS, None), range(2)):
            labels = GROUPS[group]
            perms = [perm] if perm else LABELS
            tag = digits(perm) if perm else "uniform"
            denom = len(labels) * len(perms) * 3
            key = (mode, tag, "AB"[group])
            totals = []
            for alg, axis, order in CONFIGS:
                cfg = (alg.name, str(int(axis == "x")), digits(order))
                for u, v in list(product(R, repeat=2))[1:]:
                    z = sum(
                        cost[l, p, mode, *cfg, str(r) * 3]
                        - cost[l, p, mode, *cfg, digits((r, (r + u) % 3, (r + v) % 3))]
                        for l, p, r in product(labels, perms, R)
                    )
                    full.writerow((*key, *cfg, u, v, z, denom))
                    totals.append(z)
            assert len(totals) == 192
            row = (
                *key,
                min(totals),
                max(totals),
                denom,
                sum(x > 0 for x in totals),
                totals.count(0),
                sum(x < 0 for x in totals),
            )
            small.writerow(row)
            if perm in (LABELS[0], None):
                print(*row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--aggregate-only", action="store_true")
    a = p.parse_args()
    if not a.aggregate_only:
        a.dest.mkdir(exist_ok=True, parents=True)
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            for j, name in enumerate(pool.map(block, product([a.dest], STARTS, LABELS))):
                if (j + 1) % 6 == 0:
                    print(j + 1, "of 36 partitions completed", flush=True)
    collect(a.dest)

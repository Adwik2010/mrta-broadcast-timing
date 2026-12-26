from matched import model as m
from matched.run import freeze_paths
from unittest.mock import patch
from pathlib import Path
from itertools import product
import csv, hashlib, argparse, io, gzip, time, json, os

assert __debug__
ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "later"
COUNT = {"pilot": 4, "main": 320}
START = {"pilot": 5100000, "main": 5200000}
TIMING = ("periodic", "opening")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def manifest():
    return {
        f.relative_to(ROOT).as_posix(): sha(f)
        for f in sorted(
            set(
                freeze_paths()
                + [
                    ROOT / "matched/run.py",
                    HERE / "plan.md",
                    HERE / "run.py",
                    HERE / "analyze.py",
                ]
            )
        )
    }


def status(world):
    first = []
    unique = True
    for pos in world["starts"][1]:
        ds = sorted((m.distance(pos, t), t) for t in world["tasks"])
        first.append(ds[0][1])
        unique &= ds[0][0] != ds[1][0]
    return unique, len(set(first)) == 6, tuple(first)


def select(first, n):
    count = 0
    for seed in range(first, first + 100000):
        w = m.scenario(seed)
        unique, distinct, assignments = status(w)
        yield seed, w, unique, distinct, assignments
        count += int(unique and distinct)
        if count == n:
            return
    raise RuntimeError("insufficient admissible scenarios")


def calendar(s, mode, r, arm):
    assert arm == "ideal"
    phases = s["ranks"] if mode == "even" else (0,) * 6
    return tuple((0,) + tuple(k * 6 + (phases[i] + r) % 6 for k in (1, 2, 3)) for i in range(6))


def shard(seed, s, initial):
    first_complete = min(m.distance(t, p) for t, p in zip(initial, s["starts"][1]))
    tick = []
    start = None
    opening = None
    records = []
    for timing in TIMING:
        clock = m.times if timing == "periodic" else calendar
        for i in m.ID:
            assert sorted(clock(s, "sync", r, "ideal")[i] for r in m.ID) == sorted(
                clock(s, "even", r, "ideal")[i] for r in m.ID
            )
        with patch.object(m, "times", clock):
            for mode, r in product(m.SLOTS, m.ID):
                tr = []
                obs = m.trial(s, "dispersed", "reserve", "ideal", mode, r, trace=tr)
                assert obs["tx"] == 24 and obs["rx"] == 120 and obs["exposure"] == 310
                assert all(rec[2] == initial for rec in tr[:first_complete])
                assert tr[first_complete][3] and not tr[first_complete - 1][3]
                if start is None:
                    start = tr[:first_complete]
                assert tr[:first_complete] == start
                if timing == "opening":
                    if opening is None:
                        opening = tr[:7]
                    assert tr[:7] == opening
                records.append(
                    dict(
                        seed=seed,
                        timing=timing,
                        schedule=mode,
                        rotation=r,
                        first_service=first_complete,
                        **obs,
                    )
                )
    out = io.StringIO()
    wr = csv.DictWriter(out, fieldnames=records[0], lineterminator="\n")
    wr.writeheader()
    wr.writerows(records)
    return out.getvalue().encode()


def run(stage, dest):
    if not __debug__:
        raise RuntimeError("enable assertions")
    if stage == "main":
        assert manifest() == json.loads((HERE / "frozen.json").read_text(encoding="utf8"))
    started = time.monotonic()
    dest.mkdir(parents=True, exist_ok=True)
    selected = []
    addresses = io.StringIO()
    log = csv.writer(addresses, lineterminator="\n")
    log.writerow(["seed", "unique", "distinct", "included"])
    for seed, s, u, d, initial in select(START[stage], COUNT[stage]):
        log.writerow([seed, int(u), int(d), int(u and d)])
        if not (u and d):
            continue
        path = dest / f"{seed}.csv.gz"
        if not path.exists():
            content = shard(seed, s, initial)
            temp = path.with_suffix(".part")
            temp.write_bytes(gzip.compress(content, compresslevel=6, mtime=0))
            os.replace(temp, path)
        with gzip.open(path, "rt") as f:
            keys = [
                (int(r["seed"]), r["timing"], r["schedule"], int(r["rotation"]))
                for r in csv.DictReader(f)
            ]
        assert keys == list(product([seed], TIMING, m.SLOTS, m.ID))
        selected.append(path)
        if len(selected) % 64 == 0:
            print("Complete scenarios", len(selected), flush=True)
    assert len(selected) == COUNT[stage] and set(dest.glob("*.csv.gz")) == set(selected)
    (dest / "screen.csv").write_bytes(addresses.getvalue().encode())
    (dest / "outcomes.sha256").write_bytes(
        "".join(
            sha(p) + "  " + p.name + "\n" for p in selected + [dest / "screen.csv"]
        ).encode()
    )
    print(
        "scanned",
        seed - START[stage] + 1,
        "last",
        seed,
        "retained",
        len(selected),
        "missions",
        len(selected) * 24,
        "seconds",
        time.monotonic() - started,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=COUNT)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    run(a.stage, a.destination)

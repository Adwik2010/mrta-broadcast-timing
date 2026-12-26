from pathlib import Path
import argparse
import csv, gzip, hashlib, io, json, os, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from .model import scenario, times, trial, LAYOUTS, ID, RULES, SLOTS, ARMS

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "matched"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze_paths():
    return sorted(
        set(
            [FOLDER / name for name in ("model.py", "run.py", "test_model.py", "__init__.py")]
            + [
                p
                for base in ["validation_cv", "validation_bundle"]
                for p in (ROOT / base).rglob("*.py")
                if p.name
                in (
                    "grid.py",
                    "base.py",
                    "ACBBA.py",
                    "CBAA.py",
                    "message.py",
                    "types.py",
                    "config.py",
                    "generate_scenarios.py",
                )
            ]
        )
    )


def verify():
    info = json.loads((FOLDER / "freeze.json").read_text("utf8"))
    assert info["sha256"] == {
        p.relative_to(ROOT).as_posix(): sha(p) for p in freeze_paths() + [FOLDER / "plan.md"]
    }


def cases(pilot):
    if pilot:
        return list(range(119991, 119995))
    return list(range(120000, 120192))


def runseed(seed, pilot):
    s = scenario(seed)
    out = io.StringIO()
    writer = None
    for arm in ARMS:
        if not pilot and arm != "ideal" and seed >= 120096:
            continue
        for i in ID:
            assert sorted(times(s, "sync", r, arm)[i] for r in ID) == sorted(
                times(s, "even", r, arm)[i] for r in ID
            )
        for layout in LAYOUTS:
            for rule in RULES:
                for mode in SLOTS:
                    for r in ID:
                        row = dict(
                            seed=seed,
                            arm=arm,
                            layout=layout,
                            rule=rule,
                            schedule=mode,
                            rotation=r,
                        )
                        row.update(trial(s, layout, rule, arm, mode, r))
                        if writer is None:
                            writer = csv.DictWriter(out, fieldnames=row, lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
    return out.getvalue().encode()


def compute(seed, folder, pilot):
    f = folder / f"{seed}.csv.gz"
    try:
        raw = runseed(seed, pilot)
        temp = f.with_suffix(".tmp")
        temp.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
        os.replace(temp, f)
        return seed, sha(f)
    except Exception:
        f.with_suffix(".failed.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["pilot", "main"])
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    pilot = a.mode == "pilot"
    if not pilot:
        verify()
    a.out.mkdir(parents=True, exist_ok=True)
    seeds = cases(pilot)
    expected = {p.relative_to(ROOT).as_posix(): sha(p) for p in freeze_paths()}
    spec = dict(pilot=pilot, seeds=seeds, source=expected)
    desc = a.out / "manifest.json"
    if desc.exists():
        assert spec == json.loads(desc.read_text("utf8"))
    else:
        assert not any(a.out.iterdir())
        desc.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf8")
    done = a.out / "completed.txt"
    saved = {}
    if done.exists():
        for line in done.read_text("utf8").splitlines():
            n, h = line.split()
            assert sha(a.out / (n + ".csv.gz")) == h
            saved[int(n)] = h
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        work = [pool.submit(compute, n, a.out, pilot) for n in seeds if n not in saved]
        for f in as_completed(work):
            n, h = f.result()
            with done.open("a", encoding="utf8") as fp:
                print(n, h, file=fp)
            saved[n] = h
            if len(saved) % 10 == 0 or pilot:
                print(len(saved), round(time.perf_counter() - t0, 2), flush=True)
    assert set(saved) == set(seeds)
    print("seconds", time.perf_counter() - t0)


if __name__ == "__main__":
    main()

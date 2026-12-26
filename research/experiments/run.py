import argparse, csv, gzip, hashlib, itertools, json, time, os, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from src.model import Case, simulate


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stamp():
    return {
        p: sha(p)
        for p in [
            "src/model.py",
            "configs/main.json",
            "experiment_plan.md",
            "experiments/run.py",
            "experiments/design.py",
        ]
    }


def job(task):
    c, folder, revision = task
    out = Path(folder) / (c["cell"] + ".csv.gz")
    meta = out.with_suffix(".json")
    tot = c["reps"] * len(c["schedules"]) * c["case"]["period"]
    if out.is_file() and meta.is_file():
        state = json.loads(meta.read_text())
        if state["revision"] != revision or state["sha256"] != sha(out):
            raise RuntimeError(f"Conflict {out}")
        return (c["cell"], tot, 0)
    try:
        then = time.perf_counter()
        simulate(Case())
        tmp = out.with_suffix(".part")
        j = 0
        with gzip.open(tmp, "wt", compresslevel=4, newline="") as fp:
            for seed, s, r in itertools.product(
                range(c["start"], c["start"] + c["reps"]),
                c["schedules"],
                range(c["case"]["period"]),
            ):
                res = simulate(Case(seed=seed, schedule=s, rotation=r, **c["case"]))
                if j == 0:
                    w = csv.DictWriter(fp, res.keys())
                    w.writeheader()
                w.writerow(res)
                j += 1
        assert j == tot
        tmp.replace(out)
        t = time.perf_counter() - then
        meta.write_text(
            json.dumps(dict(rows=j, sha256=sha(out), revision=revision, seconds=t), indent=1)
        )
        return c["cell"], j, round(t, 3)
    except Exception:
        out.with_suffix(".failure").write_text(traceback.format_exc())
        raise


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--dest", default="results/raw/main")
    a.add_argument("--cell", default="")
    a.add_argument("--stage", type=int, default=0)
    ns = a.parse_args()
    out = Path(ns.dest)
    out.mkdir(exist_ok=True, parents=True)
    rev = stamp()
    jobs = [
        (c, str(out), rev)
        for c in json.loads(Path("configs/main.json").read_text())
        if (not ns.stage or ns.stage == c["stage"]) and ns.cell in c["cell"]
    ]
    assert jobs
    simulate(Case())
    with ProcessPoolExecutor(ns.workers) as pool:
        k = 0
        for stage, group in itertools.groupby(jobs, key=lambda z: z[0]["stage"]):
            for name, n, t in pool.map(job, group):
                k += n
                print(name, n, t, k, flush=True)
    print("Complete", k)


if __name__ == "__main__":
    main()

from pathlib import Path
import argparse
import pandas as pd


def same(p, q):
    a = pd.read_csv(p)
    b = pd.read_csv(q)
    a = a.drop(columns=["cpu_ms"], errors="ignore")
    b = b.drop(columns=["cpu_ms"], errors="ignore")
    pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-8, rtol=0.0)
    return len(a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dest", nargs="?", type=Path, default=Path("replay"))
    ap.add_argument("--grids", action="store_true")
    arg = ap.parse_args()
    if arg.grids:
        for name in ["validation_cv", "validation_bundle"]:
            files = sorted((Path(name) / "data").glob("*.csv"))
            assert len(files) == 4
            for f in files:
                same(f, Path(name) / "replay" / f.name)
            print(name, "verified")
    else:
        paths = sorted(Path("results/raw/main").glob("*.csv.gz"))
        assert len(paths) == 201
        total = sum(same(x, arg.dest / "main" / x.name) for x in paths)
        total += same("results/raw/follow.csv.gz", arg.dest / "follow.csv.gz")
        total += same("results/raw/diagnostic.csv.gz", arg.dest / "diagnostic.csv.gz")
        total += same("results/raw/ties.csv.gz", arg.dest / "ties.csv.gz")
        total += same("results/raw/horizon.csv.gz", arg.dest / "horizon.csv.gz")
        print(total, "matched scientific rows")

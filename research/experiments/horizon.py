import csv, gzip, sys
from pathlib import Path
import numpy as np
from experiments.follow import reserve, names
from src.model import Case, scenario


def run(path):
    count = 0
    with (
        gzip.open("results/raw/follow.csv.gz", "rt") as ref,
        gzip.open(path, "xt", newline="") as f,
    ):
        w = csv.writer(f)
        w.writerow(["seed", "spread", "schedule", "rotation", "horizon"] + names)
        for row in csv.DictReader(ref):
            width = float(row["spread"])
            if row["choice"] != "anchor" or width not in (0.12, 1.0):
                continue
            seed, sch, r = int(row["seed"]), row["schedule"], int(row["rotation"])
            c = Case(
                seed=seed,
                n=20,
                policy="reserve",
                horizon=48,
                rotation=r,
                schedule=sch,
                layout="uniform",
            )
            x, y, _, _, p, *_ = scenario(c)
            x = (x - 6 * np.sqrt(c.n)) * width + 6 * np.sqrt(c.n)

            prev = np.zeros(3)
            for H in (48, 96, 256):
                v = reserve(x.copy(), y, p[0], False, H)
                assert v[-1] == 20 * H // 8
                cum = np.array([H * v[0], v[1], v[3]])
                assert np.all(cum >= prev - 1e-9)
                prev = cum
                if H == 48:
                    np.testing.assert_allclose(
                        v, [float(row[k]) for k in names], rtol=0, atol=1e-8
                    )
                else:
                    w.writerow([seed, width, sch, r, H, *v])
                    count += 1
            if count % 640 == 0:
                f.flush()
    assert count == 15360
    print(count, "extended runs and 7680 prefix checks passed")


if __name__ == "__main__":
    run(Path(sys.argv[1]))

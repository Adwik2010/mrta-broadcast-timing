import gzip, csv
import numpy as np
import pandas as pd
from pathlib import Path
from src.model import Case, simulate
from analysis.estimate import OUT


def run():
    out = Path("results/raw/phase_changes.csv.gz")
    with gzip.open(out, "wt", newline="") as fp:
        wr = csv.writer(fp)
        wr.writerow(["cell", "schedule", "seed", "rotation", "phase_changes"])
        for p in sorted(Path("results/raw/main").glob("4_*.csv.gz")):
            df = pd.read_csv(p)
            for x in df.itertuples(index=False):
                c = Case(**{k: getattr(x, k) for k in Case.__dataclass_fields__})
                row, _, _, phase, *_ = simulate(c, True)
                assert abs(row["loss"] - x.loss) < 1e-12
                moves = int(np.sum(phase[1:] != phase[:-1]))
                if c.schedule not in ("redraw", "jitter"):
                    assert moves == x.switches
                wr.writerow([p.name.split(".")[0], c.schedule, c.seed, c.rotation, moves])
    z = pd.read_csv(out)
    assert len(z) == 43008
    means = z.groupby(["cell", "schedule"]).phase_changes.mean()
    means.to_csv(OUT / "phase_changes.csv")
    print(means["4_buffer10_auction"])


if __name__ == "__main__":
    run()

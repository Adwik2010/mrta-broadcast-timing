from collections import defaultdict
import csv
import gzip
from pathlib import Path
import sys

import numpy as np


def audit(directory):
    launch = {}
    with (directory / "launch.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seed = int(row["seed"])
            assert seed not in launch
            launch[seed] = row
    seeds = list(range(140000, 140192))
    assert sorted(launch) == seeds
    values = defaultdict(lambda: np.zeros(192))
    seen = set()
    with (directory / "summary.csv").open(encoding="utf-8") as f:
        summary = list(csv.DictReader(f))
    fields = {row["metric"] for row in summary}
    with gzip.open(directory / "runs.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seed, r = int(row["seed"]), int(row["rotation"])
            channel, arm = row["channel"], row["schedule"]
            key = seed, channel, arm, r
            assert key not in seen and 0 <= r < 8
            seen.add(key)

            slots = sorted((int(x) + r) % 8 for x in launch[seed][arm])
            generated = [frame * 8 + k for frame in range(6) for k in slots]
            assert len(generated) == int(float(row["offered"])) == 120
            assert float(row["offered_bytes"]) == 122880
            received = []
            for i, stamp in enumerate(generated):
                arrival = stamp + 1
                if channel == "fifo" and i >= 3:
                    arrival = max(arrival, received[i - 3] + 1)
                received.append(arrival)
            delays = [a - g for a, g in zip(received, generated, strict=True) if a <= 48]
            assert len(delays) * 19 == float(row["delivered"])
            assert sum(a < 48 for a in received) * 19 == float(row["useful_time_copies"])
            assert sum(a > 48 for a in received) == float(row["late"])
            assert sum(delays) / len(delays) == float(row["delay"])
            assert sum(d > 1 for d in delays) * 19 == float(row["waited"])
            for field in fields:
                values[channel, arm, field][seed - seeds[0]] += float(row[field]) / 8
    assert len(seen) == 18432 and len(summary) == 264
    print(len(seen), "independent queue checks passed")
    indices = np.random.default_rng(140192).integers(0, 192, (10000, 192))
    for row in summary:
        ch, arm, ref, name = (row[k] for k in ("channel", "schedule", "reference", "metric"))
        values_by_seed = values[ch, arm, name].copy()
        if ref != "absolute":
            values_by_seed -= values[ch, ref, name]
        lo, hi = np.percentile(values_by_seed[indices].mean(axis=1), [2.5, 97.5])
        recorded = [float(row[k]) for k in ("mean", "lower", "upper")]
        np.testing.assert_allclose(
            [values_by_seed.mean(), lo, hi], recorded, rtol=1e-12, atol=1e-11
        )
    print(len(summary), "estimates and pointwise intervals independently verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    audit(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data")

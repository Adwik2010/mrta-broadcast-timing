import csv
import gzip
from pathlib import Path
import sys
import numpy as np

if __package__:
    from . import study as s
else:
    import study as s

MEASURES = s.old.MEASURES
PAIRS = (
    ("gate", "even"),
    ("gate", "fixed"),
    ("gate", "refit"),
    ("refit", "fixed"),
    ("refit", "even"),
)


def diagnostic(d):
    previous = s.ROOT / "location_check/data/evaluation.csv.gz"
    gates = np.zeros((160, 2))
    train = np.zeros((160, 2, 11))
    with gzip.open(previous, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["schedule"] == "gate" and r["placement"] == "translated":
                gates[int(r["seed"]) - 160000, s.old.CHANNELS.index(r["channel"])] += int(
                    r["area"]
                )
    with gzip.open(d / "training.csv.gz", "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["placement"] == "translated":
                train[
                    int(r["seed"]) - 160000,
                    s.old.CHANNELS.index(r["channel"]),
                    s.GRID.index(float(r["q"])),
                ] += int(r["area"])
    assert (train > 0).all() and (gates > 0).all()
    with (d / "diagnostic.csv").open("x", encoding="utf-8", newline="") as f:
        out = s.old.writer(
            f, ("channel", "q_from_first_80", "q_from_last_80", "gate_minus_crossfit_pp")
        )
        for j, ch in enumerate(s.old.CHANNELS):
            a, b = [int(x[:, j, :].sum(axis=0).argmin()) for x in np.split(train, 2)]
            paired = gates[:, j] - np.concatenate([train[:80, j, b], train[80:, j, a]])
            out.writerow((ch, s.GRID[a], s.GRID[b], paired.mean() * 100 / (8 * 1920)))


def analyze(d):
    choices = s.read_choice(d)
    assert s.old.hashes(d, s.RESULT) == (d / "results.sha256").read_text()
    diagnostic(d)
    v = np.zeros((160, 4, 4, len(MEASURES)))
    with (
        gzip.open(d / "evaluation.csv.gz", "rt", encoding="utf-8") as f,
        (d / "means.csv").open("x", encoding="utf-8", newline="") as g,
    ):
        rows = csv.DictReader(f)
        out = s.old.writer(g, (*s.old.KEYS[:4], *MEASURES))
        for i, j, k in np.ndindex(v.shape[:-1]):
            key = s.TEST[i], *s.SETTINGS[j], s.ARMS[k]
            q = ("", 1.0, 0.3, choices[s.SETTINGS[j]])[k]
            area = 0
            for r in range(8):
                row = next(rows)
                assert tuple(row[x] for x in s.old.KEYS) == tuple(map(str, (*key, q, r)))
                v[i, j, k] += np.array([float(row[m]) for m in MEASURES]) / 8
                area += int(row["area"])
            v[i, j, k, 0] = area / (1920 * 8)
            out.writerow((*key, *v[i, j, k]))
        assert next(rows, None) is None and np.isfinite(v).all()
    draws = np.random.default_rng(170160).integers(0, 160, (10000, 160))
    with (d / "summary.csv").open("x", encoding="utf-8", newline="") as f:
        out = s.old.writer(
            f,
            (
                "placement",
                "channel",
                "schedule",
                "reference",
                "metric",
                "mean",
                "lower",
                "upper",
            ),
        )
        for a, b in [(arm, "absolute") for arm in s.ARMS] + list(PAIRS):
            for j, setting in enumerate(s.SETTINGS):
                for k, m in enumerate(MEASURES):
                    x = v[:, j, s.ARMS.index(a), k]
                    if b != "absolute":
                        x = x - v[:, j, s.ARMS.index(b), k]
                    lo, hi = np.quantile(x[draws].mean(axis=1), [0.025, 0.975], method="linear")
                    out.writerow((*setting, a, b, m, x.mean(), lo, hi))
    names = ("results.sha256", "diagnostic.csv", "means.csv", "summary.csv")
    s.old.write_hash(d, "processed.sha256", s.old.hashes(d, names))
    print("Analyzed 2560 seed means and 180 estimates with intervals")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    analyze(Path(sys.argv[1]) if len(sys.argv) > 1 else s.HERE / "data")

from .robust import source, digits, PROTOCOLS, TRIPLES, IDS, OFFSETS, T
from census.game import solve
from pathlib import Path
import csv, gzip, json, itertools
from argparse import ArgumentParser


def build(folder):
    archive = source()
    names = [
        "/".join((a.name, "xy" if axes[0] == 0 else "yx", digits(order), "0" + digits((u, v))))
        for a, axes, order in PROTOCOLS
        for u, v in OFFSETS[1:]
    ]
    matrix = []
    audits = dict(missions=0, missing=0, latest=0)
    assert len(names) == len(set(names)) == 192 and len(archive) == len(set(archive)) == 256
    for k, s in enumerate(archive):
        entries = []
        with gzip.open(folder / f"r{k:03}.csv.gz", "rt") as stream:
            rows = csv.reader(stream)
            next(rows)
            for a, axes, order in PROTOCOLS:
                f = {}
                for slots in TRIPLES:
                    row = next(rows)
                    assert row[:6] == [
                        str(k),
                        digits(q for cell in s for q in cell),
                        a.name,
                        str(int(axes[0] == 0)),
                        digits(order),
                        digits(slots),
                    ]
                    visits = tuple(map(int, row[6:9]))
                    assert min(visits) >= 0 and max(visits) <= 25 and row[9:11] == ["24", "48"]
                    f[slots] = sum(v or 25 for v in visits)
                    audits["missions"] += 1
                    audits["missing"] += int(0 in visits)
                    audits["latest"] = max(audits["latest"], max(visits))
                total = [sum(f[i, (i + u) % 3, (i + v) % 3] for i in IDS) for u, v in OFFSETS]
                entries.extend(total[0] - v for v in total[1:])
            assert next(rows, None) is None
        matrix.append(entries)
    return archive, names, matrix, audits


def verify(out, names, mat):
    for label, polarity in [("help", 1), ("hurt", -1)]:
        w = out[label]
        byrow = {int(k): v for k, v in w["rows"].items()}
        bycol = {names.index(k): v for k, v in w["cols"].items()}
        assert all(k > 0 and type(k) == int for k in [*byrow.values(), *bycol.values()])
        low = min(
            sum(polarity * mat[i][j] * a for i, a in byrow.items()) for j in range(len(names))
        )
        high = max(sum(polarity * row[j] * b for j, b in bycol.items()) for row in mat)
        assert low * sum(bycol.values()) == high * sum(byrow.values())
        assert low == w["numerator"] and 3 * sum(byrow.values()) == w["denominator"]


def certify(names, A):
    out = {}
    for label, polarity in [("help", 1), ("hurt", -1)]:
        matrix = [[polarity * x for x in row] for row in A]
        r, c, v = solve(matrix)
        low = min(sum(matrix[i][j] * k for i, k in r.items()) for j in range(len(names)))
        out[label] = {
            "rows": r,
            "cols": {names[j]: w for j, w in c.items()},
            "numerator": low,
            "denominator": 3 * sum(r.values()),
            "margin": str(v / 3),
        }
    verify(out, names, A)
    return out


def small(A):
    import numpy as np
    from scipy.optimize import milp, LinearConstraint, Bounds

    out = {}
    for label, p in [("help", 1), ("hurt", -1)]:
        mat = p * np.array(A, dtype=np.int64)
        n = len(mat)
        result = milp(
            c=np.ones(n),
            integrality=np.ones(n),
            constraints=LinearConstraint(mat.T, 1, np.inf),
            bounds=Bounds(0, 12),
            options={"time_limit": 15},
        )
        if result.x is None:
            continue
        w = np.rint(result.x).astype("int64")
        assert w.min() >= 0 and (w @ mat).min() > 0
        out[label] = {
            "rows": {int(i): int(v) for i, v in enumerate(w) if v},
            "numerator": int((w @ mat).min()),
            "denominator": int(3 * w.sum()),
        }
    return out


def main(folder):
    seeds, names, A, audit = build(folder)
    out = {"audit": audit, "joint": certify(names, A)}
    if min(t["numerator"] for t in out["joint"].values()) <= 0:
        for a in ("CBAA", "ACBBA"):
            indices = [i for i, v in enumerate(names) if v.startswith(a + "/")]
            out[a] = certify([names[i] for i in indices], [[v[j] for j in indices] for v in A])
    else:
        out["short"] = small(A)
    print(audit)
    for k, v in out.items():
        if k != "audit":
            print(
                k, [(a, u["numerator"], u["denominator"], len(u["rows"])) for a, u in v.items()]
            )
    print(out.get("short", ""))
    (folder / "bounds.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    with (folder / "matrix.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "cells", *names])
        for i, (s, row) in enumerate(zip(seeds, A)):
            w.writerow([i, digits(q for cell in s for q in cell), *row])


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("dest", type=Path)
    main(p.parse_args().dest)

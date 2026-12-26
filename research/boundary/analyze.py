import csv, json, itertools
from collections import Counter
from pathlib import Path
import argparse
from .run import c, starts, code, MAPS, SLOTS
from census import analyze as an, game


def nearest(m, s):
    for x, y in s:
        values = [abs(x - i) + abs(y - j) for i, j in MAPS[m]]
        if values.count(min(values)) > 1:
            return False
    return True


def check(folder, algorithm, m):
    file = folder / (algorithm + m + ".csv.gz")
    rows = an.rows_from(file)
    runs = Counter()
    records = {}
    emb = {}
    for s in starts(m):
        key = code(s)
        pre = {}
        for horizon in (13, 25, 49):
            for slots in SLOTS:
                d = next(rows)
                slot = c.code(slots)
                assert d[:4] == [m, key, str(horizon), slot]
                at = tuple(map(int, d[4:7]))
                assert max(at) <= horizon and min(at) >= 0
                assert sum(t or horizon for t in at) == int(d[7])
                assert int(d[-2]) == horizon - 1 and int(d[-1]) == 2 * (horizon - 1)
                if slot in pre:
                    h0, ts = pre[slot]
                    assert ts == tuple(t if t <= h0 else 0 for t in at)
                pre[slot] = horizon, at
                runs["count"] += 1
                if horizon == 13:
                    if m == "A" and all(max(pt) < 3 for pt in s):
                        emb[(c.code([3 * x + y for x, y in s]), slot)] = at
                    runs["incomplete"] += min(at) == 0
                    runs["latest"] = max(runs["latest"], max(at))
                    records.setdefault(key, {})[slot] = int(d[7])
            if all(0 not in v for h, v in pre.values()):
                break
        runs["unfinished_at_last_check"] += sum(0 in v for h, v in pre.values())
    assert next(rows, None) is None and len(records) == 1716
    if m == "A":
        assert len(emb) == 120 * 27
        for ext in ("", "_extra"):
            for d in an.rows_from(Path("census") / (algorithm + ext + ".csv.gz")):
                if d[0] == "135" and d[2] == "13":
                    assert emb.pop((d[1], d[3])) == tuple(map(int, d[4:7]))
        assert not emb
        runs["embedded_checked"] = 120 * 27
    return {s: an.contrasts(f, True) for s, f in records.items()}, dict(runs)


def evaluate(out, a, m, kind, mat):
    keys = list(mat)
    j = 1 + an.NAMES.index("002")
    table = list(mat.values())
    d = {"sample": len(mat)}
    for k, label in enumerate(("even", *an.NAMES)):
        v = [row[k] for row in table]
        d[label] = [sum(t > 0 for t in v), v.count(0), sum(t < 0 for t in v)]
    for direction, pol in [("hurt", -1), ("help", 1)]:
        b = [[pol * t for t in row[1:]] for row in table]
        r, cw, w = game.solve(b)
        d[direction] = dict(
            value=str(w / (18 if kind == "unlabeled" else 3)),
            starts={keys[i]: n for i, n in r.items()},
            offsets={an.NAMES[i]: n for i, n in cw.items()},
        )
    d["first_002_loss"] = next(((s, mat[s]) for s in keys if mat[s][j] < 0), None)
    out[a][m][kind] = d


def main(folder):
    out = {}
    for a in ("CBAA", "ACBBA"):
        out[a] = {}
        for m in MAPS:
            allrows, runs = check(folder, a, m)
            out[a][m] = {"runs": runs}
            evaluate(out, a, m, "ordered", allrows)
            v = {code(s): allrows[code(s)] for s in starts(m) if nearest(m, s)}
            evaluate(out, a, m, "unique", v)
            pooled = {}
            for s, row in allrows.items():
                pooled.setdefault("".join(sorted(s)), []).append(row)
            assert all(len(x) == 6 for x in pooled.values())
            evaluate(
                out, a, m, "unlabeled", {k: list(map(sum, zip(*v))) for k, v in pooled.items()}
            )
            report = out[a][m]["ordered"]
            print(
                a,
                m,
                runs,
                report["002"],
                report["hurt"],
                report["help"],
                report["first_002_loss"],
            )
    (folder / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder)

from pathlib import Path
from unittest.mock import patch
import json, gzip, csv, sys

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent))
from later.run import calendar
from matched import model as m


def example():
    seed = 5206852
    world = m.scenario(seed)
    tasks = world["tasks"]
    assert tasks[4] == (14, 1)
    with gzip.open(P.parent / f"later/data/{seed}.csv.gz", "rt") as f:
        rows = {
            (s["schedule"], int(s["rotation"])): s
            for s in csv.DictReader(f)
            if s["timing"] == "opening"
        }
    out = {"tasks": tasks, "runs": []}
    with patch.object(m, "times", calendar):
        for mode in ("sync", "even"):
            for r in range(6):
                tr = []
                obs = m.trial(world, "dispersed", "reserve", "ideal", mode, r, trace=tr)
                assert all(v == int(rows[mode, r][k]) for k, v in obs.items())
                assert obs["area"] == (83 if mode == "even" and r == 3 else 78)
                if r != 3:
                    continue
                tx = calendar(world, mode, r, "ideal")
                visits = [min(t for t, x, g, v in tr if job in v) for job in tasks]
                assert sum(visits) == obs["area"]
                assert all(len(set(g)) == 6 for t, x, g, v in tr[:7])
                out["runs"].append(
                    {
                        "area": obs["area"],
                        "first": visits,
                        "tx": tx,
                        "p": [x for t, x, g, v in tr[:19]],
                        "g": [
                            [tasks.index(z) if z else None for z in g] for t, x, g, v in tr[:19]
                        ],
                    }
                )
    a, b = out["runs"]
    assert a["p"][:8] == b["p"][:8] and a["g"][:7] == b["g"][:7]
    assert a["g"][7] == [8, 4, 7, 1, 7, 8] and b["g"][7] == [4, 4, 7, 1, 7, 4]
    assert b["tx"][1][1] == 6 and b["tx"][0][1] == 8 and b["g"][9][1] == 7
    assert [(i, x, y) for i, (x, y) in enumerate(zip(a["first"], b["first"])) if x != y] == [
        (4, 13, 18)
    ]
    return out


if __name__ == "__main__":
    data = example()
    template = (P / "case_template.html").read_text(encoding="utf8")
    assert template.count("__TRACE__") == 1
    (P / "one_mission.html").write_text(
        template.replace("__TRACE__", json.dumps(data, separators=(",", ":"))),
        encoding="utf8",
        newline="\n",
    )
    print(
        "12 replayed missions, ten first visits. Five rotations tie at 78. Rotation 3:",
        [r["first"] for r in data["runs"]],
    )

from pathlib import Path
import json, argparse
import numpy as np
from scipy.optimize import LinearConstraint, Bounds, milp
from .joint import matrix


def search(folder):
    x, y = [matrix(folder, "A", a) for a in ("CBAA", "ACBBA")]
    names = sorted(x)
    values = np.array([x[s] + y[s] for s in names], dtype=np.int64)
    result = {}
    for sign, label in [(1, "help"), (-1, "hurt")]:
        t = sign * values
        n = len(t)
        r = milp(
            c=np.ones(n),
            integrality=np.ones(n),
            constraints=LinearConstraint(t.T, 1, np.inf),
            bounds=Bounds(0, 10),
            options=dict(time_limit=20),
        )
        assert r.x is not None
        w = np.rint(r.x).astype(np.int64)
        assert (w >= 0).all() and (w @ t >= 1).all()
        result[label] = {names[i]: int(k) for i, k in enumerate(w) if k}
        print(label, result[label], w @ values)
        for key in result[label]:
            print(key, x[key], y[key])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    opt = p.parse_args()
    out = search(opt.folder)
    (opt.folder / "search.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")

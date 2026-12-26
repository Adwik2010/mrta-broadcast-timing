from pathlib import Path
import json
import pandas as pd
import numpy as np
from src.model import scenario, Case, kernel


def traces():
    data = {}
    count = 0
    for file in ["witness", "swapped"]:
        df = pd.read_csv("results/processed/" + file + ".csv.gz")
        for row in df[df.P == 6].itertuples():
            k = 2 if file == "swapped" else 1 - row.shared
            u, v, r = row.offsetB, row.offsetC, row.rotation
            a = list(scenario(Case(n=3, density=1, period=6, horizon=72)))
            a[0][:, 0] = [[-15, -15, -15], [-13, 13, 41], [-13, 41, 13]][k]
            a[0][:, 1] = 0.0
            a[1][:, 0] = [0, 28, -28]
            a[1][:, 1] = 0.0
            a[4][:] = [r, (r + u) % 6, (r + v) % 6]
            met, pos, goals, *_ = kernel(*a, 6, 72, 2, 0, 3, 3, 0, 1, 0.0, True)
            times = [
                int(np.flatnonzero(((pos[1:, :, 0] == x) & (goals == j)).any(axis=1))[0]) + 1
                for j, x in enumerate([0, 28, -28])
            ]
            assert times == [row.X, row.Y, row.Z]
            assert abs(met[0] * 216 - row.total) < 1e-7
            assert np.array_equal(pos, pos.astype(int))
            claims = ["".join("XYZ-"[g] for g in line) + "-" for line in goals.T]
            data[f"{k}{u}{v}{r}"] = [times, pos[:, :, 0].astype(int).T.tolist(), claims]
            count += 1
    assert len(data) == count == 648
    return data


def main():
    here = Path(__file__).parent
    body = (here / "template.html").read_text(encoding="utf8")
    text = body.replace(
        "__REPLAY_DATA__", json.dumps(traces(), separators=(",", ":"), sort_keys=True)
    )
    (here / "broadcasts.html").write_text(text, encoding="utf8")
    print("648 traces verified and embedded")


if __name__ == "__main__":
    main()

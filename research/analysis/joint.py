import pandas as pd
from analysis.estimate import OUT


def summarize():
    d = pd.read_csv("results/raw/follow.csv.gz")
    keep = ["choice", "spread", "rotation", "seed"]
    a = d.set_index(keep + ["schedule"])[["loss", "distance", "duplicate_time"]].sort_index()
    assert a.index.is_unique and len(a) == 38400
    gap = a.xs("sync", level="schedule") - a.xs("even", level="schedule")
    assert not gap.isna().any().any()
    by_map = gap.groupby(level=["choice", "spread", "seed"]).mean()
    by_map["less_travel_longer_wait"] = (by_map.loss < -1e-12) & (by_map.distance > 1e-12)
    pairwise = (gap.loss < -1e-12) & (gap.distance > 1e-12)
    counts = pairwise.groupby(level=["choice", "spread", "seed"]).sum()
    by_map["joint_rotations"] = counts
    anchor = counts.loc["anchor", 1.0]
    print("Matched pairs and scenarios with all eight", anchor.sum(), (anchor == 8).sum())
    by_map.to_csv(OUT / "joint.csv")
    rot = gap.groupby(level=["choice", "spread", "rotation"]).mean()
    rot.to_csv(OUT / "by_rotation.csv")
    print("Joint scenario counts")
    print(by_map.groupby(level=[0, 1]).less_travel_longer_wait.sum())
    print("Rotation means, sync minus even")
    print(rot.loc["anchor"].loc[[0.12, 1.0]])


if __name__ == "__main__":
    summarize()

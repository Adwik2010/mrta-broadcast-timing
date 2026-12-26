import csv, gzip
from src.model import Case, simulate

fields = ["loss", "completion", "duplicate_time", "distance", "changes", "offered"]
n = 0
errors = {k: 0 for k in fields}
with gzip.open("replay/follow.csv.gz", "rt") as f:
    for row in csv.DictReader(f):
        if row["choice"] != "anchor" or float(row["spread"]) not in [0.12, 1]:
            continue
        b = simulate(
            Case(
                seed=int(row["seed"]),
                n=20,
                policy="reserve",
                horizon=48,
                layout=("depot" if float(row["spread"]) == 0.12 else "uniform"),
                schedule=row["schedule"],
                rotation=int(row["rotation"]),
            )
        )
        for k in fields:
            errors[k] = max(errors[k], abs(float(row[k]) - b[k]))
        n += 1
print(n, errors)
assert n == 7680 and max(errors.values()) < 1e-8

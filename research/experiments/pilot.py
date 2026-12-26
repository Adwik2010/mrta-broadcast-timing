import csv, time, statistics, pathlib
from src.model import Case, simulate


def run():
    start = time.perf_counter()
    with pathlib.Path("results/raw/pilot.csv").open("w", newline="") as f:
        writer = None
        for n, layout in [(10, "depot"), (10, "uniform"), (50, "depot")]:
            for policy in (
                ["auction", "reserve", "greedy", "direct"] if n == 10 else ["auction"]
            ):
                diff = []
                end = []
                ms = []
                for seed in range(16):
                    by = []
                    for schedule in ("sync", "even"):
                        vals = []
                        for r in range(8):
                            x = simulate(
                                Case(
                                    seed,
                                    n,
                                    layout=layout,
                                    horizon=48,
                                    policy=policy,
                                    schedule=schedule,
                                    rotation=r,
                                )
                            )
                            if writer is None:
                                writer = csv.DictWriter(f, x.keys())
                                writer.writeheader()
                            writer.writerow(x)
                            vals.append(x["loss"])
                            ms.append(x["cpu_ms"])
                            end.append(x["completion"])
                        by.append(statistics.mean(vals))
                    diff.append(by[0] - by[1])
                f.flush()
                print(
                    n,
                    layout,
                    policy,
                    "mean, SD, completion, median ms",
                    *[
                        round(x, 5)
                        for x in (
                            statistics.mean(diff),
                            statistics.stdev(diff),
                            statistics.mean(end),
                            statistics.median(ms),
                        )
                    ],
                )
    print("elapsed", time.perf_counter() - start)


if __name__ == "__main__":
    run()

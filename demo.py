import argparse
from itertools import count
from statistics import mean

from research.later.independent import design, simulate


def compare(seed):
    unique, distinct, *scenario = design(seed)
    if not (unique and distinct):
        raise ValueError("The opening must give all six robots unique, distinct targets.")

    rows = []
    prefix = None
    for rotation in range(6):
        waits = []
        for schedule in ("sync", "even"):
            metrics, history = simulate(*scenario, "opening", schedule, rotation)
            if prefix is None:
                prefix = history
            if history != prefix or metrics[8:10] != (24, 120):
                raise RuntimeError("Unmatched opening or transmission budget")
            waits.append(metrics[1])
        rows.append(tuple(waits))
    return rows


def replay():
    effects = []
    for seed in count(5_200_000):
        unique, distinct, *_ = design(seed)
        if not (unique and distinct):
            continue
        outcomes = compare(seed)
        effects.append(sum(sync - even for sync, even in outcomes))
        if len(effects) == 320:
            break

    print(f"\n{len(effects)} scenarios, {len(effects) * 12:,} simulated missions")
    print(f"Mean waiting saved by staggering: {100 * mean(effects) / (6 * 10 * 31):+.4f} pp")
    print(
        f"Improved: {sum(d > 0 for d in effects)}   Tied: {effects.count(0)}   "
        f"Delayed: {sum(d < 0 for d in effects)}"
    )


def main():
    parser = argparse.ArgumentParser(description="Replay paired six-robot reservations.")
    parser.add_argument("--all", action="store_true", help="Replay all 320 eligible maps.")
    args = parser.parse_args()
    print("Six robots, ten tasks, 24 broadcasts per mission")
    print("Total waiting, in task-ticks. Lower is better.\n")
    print(f"{'Rotation':>8}  {'Synchronized':>12}  {'Staggered':>10}  {'Saved':>7}")
    for r, (sync, even) in enumerate(compare(5_206_852)):
        print(f"{r:8d}  {sync:12d}  {even:10d}  {sync - even:+7d}")
    if args.all:
        replay()


if __name__ == "__main__":
    main()

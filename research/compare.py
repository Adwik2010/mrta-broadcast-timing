import argparse
from dataclasses import replace
from statistics import mean

from src.model import LINKS, POLICIES, SCHEDULES, Case, simulate


def summarize(case, seeds):
    rows = [
        simulate(replace(case, seed=seed, rotation=r))
        for seed in seeds
        for r in range(case.period)
    ]
    return {
        name: mean(row[name] for row in rows)
        for name in ("loss", "completion", "distance", "offered", "delivered")
    }


def probability(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("Use a probability between 0 and 1.")
    return number


def main():
    cli = argparse.ArgumentParser(description="Compare broadcast schedules on paired maps.")
    cli.add_argument("--policy", choices=POLICIES, default="reserve")
    cli.add_argument("--channel", choices=LINKS, default="ideal")
    cli.add_argument("--robots", type=int, choices=(5, 10, 20, 50), default=20)
    cli.add_argument("--density", type=int, choices=(1, 2, 4), default=2)
    cli.add_argument("--loss", type=probability, default=0)
    cli.add_argument("--persistence", type=probability, default=0)
    cli.add_argument("--first", type=int, default=60000)
    cli.add_argument("--count", type=int, default=8)
    cli.add_argument(
        "--schedules",
        nargs="+",
        choices=SCHEDULES,
        default=["sync", "even", "random", "jitter", "adaptive"],
    )
    args = cli.parse_args()
    if args.first < 0 or args.count < 1:
        cli.error("Use a nonnegative first seed and a positive count.")

    world = Case(
        n=args.robots,
        density=args.density,
        policy=args.policy,
        horizon=48,
        channel=args.channel,
        loss_p=args.loss,
        rho=args.persistence,
    )
    seeds = range(args.first, args.first + args.count)
    print(
        f"{world.n} robots, {world.n * world.density} tasks, {world.policy} on {world.channel}"
    )
    print(f"{len(seeds)} scenarios, {world.period} rotations per schedule and scenario")
    for layout in ("depot", "uniform"):
        print(f"\n{layout.upper()}")
        print(
            f"{'Schedule':12} {'Waiting':>9} {'Completed':>10} {'Travel':>10} {'Sends':>8} {'Receipts':>10}"
        )
        for mode in args.schedules:
            stats = summarize(replace(world, layout=layout, schedule=mode), seeds)
            print(
                f"{mode:12} {stats['loss']:9.2%} {stats['completion']:10.2%} "
                f"{stats['distance']:10.2f} {stats['offered']:8.1f} {stats['delivered']:10.1f}"
            )


if __name__ == "__main__":
    main()

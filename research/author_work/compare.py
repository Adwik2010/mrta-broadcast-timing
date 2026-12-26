import argparse, csv, hashlib, json, sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from matched.model import ARMS, LAYOUTS, RULES, SLOTS, ID, scenario, trial
from matched.run import verify


def run(args):
    assert __debug__
    verify()
    dest = args.output
    if args.first < 0 or args.count < 1:
        raise ValueError("Use a nonnegative seed and positive count")
    if len(set(args.rule)) != len(args.rule):
        raise ValueError("Specify each rule once")
    dest.mkdir(parents=True, exist_ok=False)
    record = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    record["script"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    record["simulation_manifest"] = hashlib.sha256(
        (root / "matched/freeze.json").read_bytes()
    ).hexdigest()
    record["python"] = sys.version
    if args.note:
        b = args.note.read_bytes()
        (dest / "plan.txt").write_bytes(b)
        record["note_sha256"] = hashlib.sha256(b).hexdigest()
    record["seen_matched_seeds"] = [
        x
        for x in range(args.first, args.first + args.count)
        if (119991 <= x <= 119994 or 120000 <= x <= 120191 or 210001 <= x <= 210006)
    ]
    (dest / "selection.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    if record["seen_matched_seeds"]:
        print("Some settings overlap earlier matched evaluations or checks.")
    with (
        (dest / "trials.csv").open("x", newline="") as f,
        (dest / "scenarios.csv").open("x", newline="") as g,
    ):
        w = None
        u = csv.writer(g, lineterminator="\n")
        u.writerow(["seed", "rule", "layout", "sync_pp", "even_pp", "sync_minus_even_pp"])
        for seed in range(args.first, args.first + args.count):
            s = scenario(seed)
            for rule in args.rule:
                for layout in LAYOUTS:
                    scores = []
                    for mode in SLOTS:
                        total = 0
                        for r in ID:
                            x = trial(s, layout, rule, args.arm, mode, r)
                            rec = dict(
                                seed=seed,
                                arm=args.arm,
                                layout=layout,
                                rule=rule,
                                schedule=mode,
                                rotation=r,
                                **x,
                            )
                            if w is None:
                                w = csv.DictWriter(f, fieldnames=rec, lineterminator="\n")
                                w.writeheader()
                            w.writerow(rec)
                            total += x["area"]
                        scores.append(100 * total / (len(ID) * x["exposure"]))
                    u.writerow([seed, rule, layout, *scores, scores[0] - scores[1]])
            f.flush()
            g.flush()
    print("Done. Read scenarios.csv by seed. Six rotations are repeated measurements.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Run a human-selected comparison without changing any manuscript estimates."
    )
    p.add_argument("--first", required=True, type=int)
    p.add_argument("--count", required=True, type=int)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--rule", nargs="+", required=True, choices=RULES)
    p.add_argument("--note", type=Path, help="optional copy of a dated research note")
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())

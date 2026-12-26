from check import C, D, load
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import boundary.independent as alt


def main():
    extra = []
    if "--include-uniform" in sys.argv:
        extra = [
            int(i)
            for i in (Path(__file__).parent / "equal_ids.txt").read_text().split()
            if int(i) not in D
        ]
    if "--all-layouts" in sys.argv:
        extra = [i for i in range(256) if i not in C and i not in D]
    S, _ = load([*C, *D, *extra])
    assert all(alt.STARTS[i] == S[i] for i in alt.STARTS)
    alt.STARTS = S
    rows = {
        (i, h, k): alt.replay(i, *h, k)
        for i in S
        for h in alt.CONFIGS
        for k in alt.product(alt.R, repeat=3)
    }
    assert len(rows) == 648 * len(S)
    alt.compare(rows)


if __name__ == "__main__":
    main()

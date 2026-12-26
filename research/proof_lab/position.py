from pathlib import Path
from itertools import product, permutations
import csv, json

here = Path(__file__).resolve().parent


def build():
    with (here.parent / "boundary/robust_data/matrix.csv").open() as f:
        source = csv.reader(f)
        head = next(source)
        rows = list(source)
    labels = [
        "/".join([a, b, "".join(c)])
        for a, b, c in product(["CBAA", "ACBBA"], ["xy", "yx"], permutations("012"))
    ]
    cols = ["0" + str(i) + str(j) for i, j in product(range(3), repeat=2)]
    assert head[2:] == [k + "/" + v for k in labels for v in cols[1:]]
    assert len(rows) == 256
    starts = []
    scores = []
    for j, (i, code, *e) in enumerate(rows):
        assert j == int(i) and len(e) == 192 and len(code) == 6
        starts.append([int(code[k]) * 8 + int(code[k + 1]) for k in range(0, 6, 2)])
        scores.append([[0] + [int(x) for x in e[h : h + 8]] for h in range(0, len(e), 8)])
    for h in range(24):
        for i in [38, 145, 16, 44, 82, 196]:
            assert scores[i][h][0] == 0
        assert scores[38][h][8] + scores[145][h][3] >= 8
    assert sum(max(scores[i][0]) for i in [38, 145]) == 8
    import sys

    sys.path.insert(0, str(here.parent))
    from couplings.check import A, B, C, D

    groups = [[(i, 1) for i in A + B], [*C.items(), *D.items()]]
    data = dict(groups=groups, starts=starts, scores=scores, labels=labels, cols=cols)
    page = (
        (here / "position_template.html")
        .read_text(encoding="utf8")
        .replace("@ARCHIVE@", json.dumps(data, separators=(",", ":")))
    )
    (here / "position.html").write_text(page, encoding="utf8", newline="\n")


if __name__ == "__main__":
    build()

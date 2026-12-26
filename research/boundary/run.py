from pathlib import Path
from itertools import product, permutations
from functools import partial
import argparse, time
from census import run as c

COORDS = tuple(product(range(4), repeat=2))
MAPS = {"A": ((0, 1), (1, 0), (1, 2)), "B": ((0, 0), (0, 3), (3, 0))}
SLOTS = tuple(product(range(3), repeat=3))


def starts(m):
    return permutations([cell for cell in COORDS if cell not in MAPS[m]], 3)


def code(v):
    return "".join(format(4 * x + y, "X") for x, y in v)


def rows(a, m):
    g = c.load_grid(a)
    g.GRID = 4
    g.Robot = partial(g.Robot, grid_size=g.GRID)
    assert g.Robot("00", (0, 0), set(MAPS[m])).grid_size == 4
    t0 = time.perf_counter()
    for n, s in enumerate(starts(m)):
        old = {}
        for h in (13, 25, 49):
            for p in SLOTS:
                result = c.evaluate(g, MAPS[m], s, p, h)
                if p in old:
                    prev, ts = old[p]
                    assert tuple(t if t <= prev else 0 for t in result[:3]) == ts
                old[p] = h, result[:3]
                yield (m, code(s), h, c.code(p), *result)
            if all(0 not in v for _, v in old.values()):
                break
        if (n + 1) % 400 == 0:
            print(a, m, n + 1, round(time.perf_counter() - t0, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("allocator", choices=c.PINS)
    p.add_argument("folder", type=Path)
    opt = p.parse_args()
    opt.folder.mkdir(parents=True, exist_ok=True)
    for m in MAPS:
        c.write_rows(
            opt.folder / (opt.allocator + m + ".csv.gz"), c.FIELDS, rows(opt.allocator, m)
        )

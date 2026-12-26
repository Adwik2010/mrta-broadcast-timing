import csv
import gzip
import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RULES = ("CBAA", "ACBBA")
STARTS = ("328", "C85", "0CD", "3D8", "ED5")
SLOTS = tuple("".join(s) for s in itertools.product("012", repeat=3))
OFFSETS = tuple(s for s in SLOTS if s[0] == "0")


def extract(directory):
    raw = {}
    for rule in RULES:
        runs = raw[rule] = {s: {} for s in STARTS}
        with gzip.open(
            directory / (rule + "A.csv.gz"), "rt", encoding="ascii", newline=""
        ) as stream:
            for r in csv.DictReader(stream):
                code, slot = r["starts"], r["slots"]
                if r["map"] != "A" or code not in runs or r["H"] != "13":
                    continue
                ts = [int(r["T" + i]) for i in "012"]
                if slot in runs[code] or slot not in SLOTS:
                    raise ValueError(f"{rule} {code} {slot} duplicate or unknown slot triple")
                if min(ts) < 1 or max(ts) > 13 or sum(ts) != int(r["F"]):
                    raise ValueError(f"{rule} {code} {slot} invalid first visits or F")
                if (r["broadcasts"], r["deliveries"]) != ("12", "24"):
                    raise ValueError(f"{rule} {code} {slot} inconsistent packet counts")
                runs[code][slot] = ts
        for s, rows in runs.items():
            if set(rows) != set(SLOTS):
                raise ValueError(f"Incomplete records for {rule} {s}")
    return raw


IDS = ("38", "145", "16", "44", "82", "196")
TARGETS = ((0, 1), (4, 6), (7, 1))
ORDERS = tuple("".join(p) for p in itertools.permutations("012"))
PROTOCOLS = tuple("/".join(p) for p in itertools.product(RULES, ("xy", "yx"), ORDERS))


def check_positions(code):
    if len(code) != 6 or set(code) - set("01234567"):
        raise ValueError("Invalid coordinate string")
    points = tuple(zip(map(int, code[::2]), map(int, code[1::2])))
    if len(set(points + TARGETS)) != 6:
        raise ValueError("An initial position overlaps another position or a target")
    nearest = []
    for x, y in points:
        d = [abs(x - u) + abs(y - v) for u, v in TARGETS]
        if d.count(min(d)) != 1:
            raise ValueError("Initial nearest target tied")
        nearest.append(d.index(min(d)))
    if len(set(nearest)) == 3:
        raise ValueError("No shared nearest target")


def extract_robust(directory):

    raw = {p: {s: {} for s in IDS} for p in PROTOCOLS}
    codes = {}
    for s in IDS:
        with gzip.open(
            directory / f"r{int(s):03}.csv.gz", "rt", newline="", encoding="ascii"
        ) as f:
            for r in csv.DictReader(f):
                if r["id"] != s or codes.setdefault(s, r["start"]) != r["start"]:
                    raise ValueError(f"Start mismatch in file for {s}")
                axis = {"1": "xy", "0": "yx"}[r["xfirst"]]
                key = "/".join((r["rule"], axis, r["order"]))
                runs, slot = raw[key][s], r["phases"]
                if slot not in SLOTS or slot in runs:
                    raise ValueError(f"{key} {s} {slot} duplicate or unknown slot triple")
                ts = [int(r["T" + i]) for i in "012"]
                if not all(1 <= t <= 25 for t in ts):
                    raise ValueError(f"{key} {s} {slot} missing or invalid first visit")
                if (r["tx"], r["rx"]) != ("24", "48"):
                    raise ValueError(f"{key} {s} {slot} inconsistent packet counts")
                runs[slot] = ts
        check_positions(codes[s])
        if any(set(raw[p][s]) != set(SLOTS) for p in PROTOCOLS):
            raise ValueError(f"Incomplete records for {s}")
    if len(set(codes.values())) != len(IDS):
        raise ValueError("Repeated start")
    return raw, codes


def check(raw, starts=STARTS, protocols=RULES):

    for protocol in protocols:
        for off in OFFSETS:
            gaps = []
            for s in starts:
                rows = raw[protocol][s]
                alt = ["".join(str((t + int(x)) % 3) for x in off) for t in range(3)]
                gaps.append(sum(sum(rows[str(t) * 3]) - sum(rows[alt[t]]) for t in range(3)))
            if off == "000" and any(gaps):
                raise ValueError(f"{protocol} nonzero sync gap")
            if off != "000" and (sum(gaps[:2]) < 2 or sum(gaps[2:]) > -1):
                raise ValueError(f"{protocol} {off} certificate fails for {gaps}")


def render(raw, codes=None):
    if codes is None:
        check(raw)
        name = "template.html"
    else:
        check(raw, IDS, PROTOCOLS)
        name = "robust_template.html"
    text = (HERE / name).read_text(encoding="utf8")
    data = {
        "@DATA@": json.dumps(raw, sort_keys=True, separators=(",", ":")),
        "@STYLE@": (HERE / "lab.css").read_text(encoding="utf8"),
        "@SCRIPT@": (HERE / "lab.js").read_text(encoding="utf8"),
    }
    if codes is not None:
        data["@POSITIONS@"] = json.dumps(codes, sort_keys=True, separators=(",", ":"))
    for marker, value in data.items():
        if text.count(marker) != 1:
            raise ValueError(f"Expected one insertion point for {marker}")
        text = text.replace(marker, value)
    return text


if __name__ == "__main__":
    folder = HERE.parent / "boundary"
    small = render(extract(folder / "data"))
    large = render(*extract_robust(folder / "robust_data"))
    (HERE / "index.html").write_text(small, encoding="utf8", newline="\n")
    (HERE / "robust.html").write_text(large, encoding="utf8", newline="\n")
    print("4 x 4 grid verified for 270 runs and 16 nonsynchronous columns plus sync.")
    print("8 x 8 grid verified for 3,888 runs and 192 nonsynchronous columns plus sync.")

"""Wu et al. Table 6 ablations with the paper's 4,000 proposal budget."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
import sys

from . import schneider, wu
from .check import read
from .extended import expect
from .quality import meets

RULES = (
    ("reverse",),
    ("shift",),
    ("swap",),
    ("swap", "reverse"),
    ("swap", "shift"),
    ("shift", "reverse"),
    ("swap", "shift", "reverse"),
)
TARGETS = {
    "C.elegans": (0.272, 0.211, 0.256, 0.260, 0.216, 0.212, 0.212),
    "Airports-Brazil": (0.176, 0.170, 0.181, 0.182, 0.171, 0.171, 0.168),
    "Jazz": (0.334, 0.320, 0.294, 0.307, 0.293, 0.277, 0.246),
    "Fat200": (0.189, 0.154, 0.214, 0.166, 0.156, 0.134, 0.138),
    "David-Copperfield": (0.244, 0.217, 0.221, 0.217, 0.216, 0.222, 0.210),
    "Ce-Gt": (0.084, 0.071, 0.078, 0.081, 0.071, 0.071, 0.072),
    "Email-univ": (0.237, 0.206, 0.222, 0.223, 0.200, 0.206, 0.208),
    "USAir97": (0.102, 0.086, 0.090, 0.094, 0.095, 0.082, 0.085),
}


def jobs(cache):
    for graphs in (schneider.graphs(cache), wu.empirical(cache)):
        for name, g in graphs:
            for i, operators in enumerate(RULES, 1):
                for seed in wu.SEEDS:
                    yield name, i, operators, seed, g


def run(job):
    name, rule, operators, seed, g = job
    model = schneider.MHRL(random_state=seed, operators=operators)
    order = model.select(g, len(g))
    index = {v: i for i, v in enumerate(g)}
    return (
        name,
        rule,
        seed,
        " ".join(str(index[v]) for v in order),
        " ".join(map(str, wu.curve(g, order))),
    )


def summaries(root):
    rows = read(root / "mhrl_operators.csv", ["graph", "rule", "seed"])
    expect(
        rows,
        (
            (name, str(i), str(seed))
            for name in TARGETS
            for i in range(1, 8)
            for seed in wu.SEEDS
        ),
    )
    extra = read(root / "wu_mhrl.csv", ["graph", "seed"])
    baseline = read(root / "schneider.csv", ["graph", "method"])
    sizes = {"C.elegans": 297, "Jazz": 198, "David-Copperfield": 112}
    sizes.update({name: info[0] for name, info in wu.REAL.items()})
    for name, targets in TARGETS.items():
        for i, target in enumerate(targets, 1):
            values = []
            for seed in wu.SEEDS:
                row = rows[name, str(i), str(seed)]
                value = wu.score(row, sizes[name])
                if i == 7:
                    if name in wu.REAL:
                        other = extra[name, str(seed)]
                        if any(row[f] != other[f] for f in ("order", "lcc")):
                            raise ValueError("Invalid Table 6 full order")
                    elif value != float(baseline[name, "MHRL"]["values"].split()[seed]):
                        raise ValueError("Invalid Table 6 full score")
                values.append(value)
            yield name, i, median(values), target


def report(root, stream):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        ("graph", "rule", "operators", "median_R", "table6", "meets_target")
    )
    for name, rule, actual, ref in summaries(root):
        writer.writerow(
            (
                name,
                rule,
                " ".join(RULES[rule - 1]),
                actual,
                ref,
                meets("MHRL-R", actual, ref),
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        help="Download cache or, with --summarize, the results directory",
    )
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        report(args.directory, sys.stdout)
    else:
        print("graph,rule,seed,order,lcc", flush=True)
        with ProcessPoolExecutor(max_workers=4) as pool:
            for row in pool.map(run, jobs(args.directory)):
                print(*row, sep=",", flush=True)

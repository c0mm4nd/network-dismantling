"""Compare fixed alternate configurations without replacing the main measurements."""

import argparse
import csv
from pathlib import Path
from statistics import median
import sys

from network_dismantling.edge_selectors import BPDH

from . import email_cores, finder_nd, schneider, shapley, tas
from . import acquaintance_full, girvan, tad_refined, shear_splits, wu_refinement
from .check import compare, read
from .extended import expect
from .quality import meets


def alternatives(root, cache):
    mind = read(root / "mind.csv", ["graph"])
    for name, area in finder_nd.scores(root, read, expect):
        ratio = 100 * area / float(mind[name,]["mind_auc"])
        yield name, "FINDER/MIND", "released checkpoint alone", ratio

    runs = read(root / "mhrl.csv", ["graph", "iterations", "seed"])
    for name in schneider.REFERENCES:
        values = [float(runs[name, "8000", str(i)]["robustness"]) for i in range(3)]
        yield name, "MHRL-R", "8000 iterations", median(values)

    for name, metric, value, _ in shapley.comparisons(
        root, read, expect, adaptive=True
    ):
        yield name, metric, "resample after every cut", value

    targets = read(root / "tas.csv", ["graph", "method"])
    for name in tas.REFERENCES:
        yield name, "SPR", "greedy reinsertion", float(
            targets[name, "SPR"]["reinserted_median"]
        )

    g = email_cores.graph(cache)
    rows = read(root / "email_cores.csv", ["method"])
    for method in ("BPDH", "BPDH_Accurate"):
        cuts = [tuple(map(int, e.split("-"))) for e in rows[method,]["cuts"].split()]
        refined = BPDH.refine_forest_cut(g, cuts, max_component=11)
        yield "Email-LCC11", method + "-edges", "restore redundant edges", len(
            refined
        ) / g.size()

    for name, metric, value, _ in girvan.comparisons(root, read, expect, refined=True):
        yield name, metric, "modularity refinement", value

    yield from tad_refined.comparisons(root, read, expect)
    yield from acquaintance_full.comparisons(root, read, expect)
    yield from shear_splits.comparisons(root, cache, read, expect)
    for method in ("MHRL", "AMH"):
        for name, _, result, _ in wu_refinement.scores(root, method, expect):
            if method == "MHRL" and name in schneider.REFERENCES:
                # The original three points already report the 8,000-step run.
                continue
            yield name, method + "-R", "4000 iterations + adjacent exchanges", result


def write_report(stream, root, cache):
    baseline = read(root / "published.csv", ["graph", "comparison"])
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        (
            "graph",
            "comparison",
            "configuration",
            "unit",
            "main",
            "alternate",
            "reference",
            "meets_target",
        )
    )
    for name, metric, label, actual in alternatives(root, cache):
        row = baseline[name, metric]
        target = float(row["published"])
        if actual <= 0:
            raise ValueError("Invalid alternate measurement")
        writer.writerow(
            (
                name,
                metric,
                label,
                row["unit"],
                row["measured"],
                actual,
                row["published"],
                meets(metric, actual, target),
            )
        )


def check_configurations(root, cache):
    """Recompute target coverage without promoting alternate scores to main."""
    main = {
        (name, metric): (target, passed)
        for name, metric, _, target, passed in compare(root)
    }
    covered = {key for key, (_, passed) in main.items() if passed}
    print(f"Main configurations {len(covered)}/{len(main)}")
    seen = set()
    for name, metric, _, actual in alternatives(root, cache):
        key = (name, metric)
        if key in seen or key not in main or actual <= 0:
            raise ValueError(f"Invalid alternate measurement for {key}")
        seen.add(key)
        if meets(metric, actual, main[key][0]):
            covered.add(key)
    for name, metric in sorted(main.keys() - covered):
        print(f"MISS {name} {metric}")
    print(f"Main or alternate configurations {len(covered)}/{len(main)}")
    return len(covered) == len(main)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check main and alternate coverage together",
    )
    args = parser.parse_args()
    if args.check:
        sys.exit(0 if check_configurations(args.root, args.cache) else 1)
    write_report(sys.stdout, args.root, args.cache)

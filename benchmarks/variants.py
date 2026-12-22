"""Compare fixed alternate configurations without replacing the main measurements."""

import csv
from pathlib import Path
from statistics import median
import sys

from network_dismantling.edge_selectors import BPDH

from . import email_cores, finder_nd, schneider, shapley, tas
from .check import read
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


if __name__ == "__main__":
    write_report(sys.stdout, Path(sys.argv[1]), Path(sys.argv[2]))

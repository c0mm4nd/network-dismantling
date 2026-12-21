"""Export every publication comparison, including cases outside tolerance."""

import argparse
import csv
from pathlib import Path
import sys
from .check import compare, read
from .quality import direction, limit as boundary


def units(metric):
    if metric.endswith("-cost"):
        return "cut cost", "no excess"
    if metric.endswith("-vertices"):
        return "residual vertices", "no excess"
    if metric.endswith("-fraction") and metric != "CEP-fraction":
        return "vertex fraction", "0.02"
    if metric.endswith("-LCC"):
        return "LCC fraction", "0.02"
    if metric.endswith("-ANC"):
        return "prefix ANC (figure estimate)", "3% relative"
    if metric.endswith("-AUC"):
        return "normalized AUC", "3% relative"
    if metric.endswith("/MIND"):
        return "relative AUC (MIND=100)", "3% relative"
    if metric.endswith("-label-errors"):
        return "mismatched labels", "exact"
    if metric.startswith("DistanceCriticalNodes"):
        return "pairs", "exact"
    if metric.endswith("-R") or metric == "CEP-robustness":
        return "robustness", "0.02"
    if metric.startswith("TAD@"):
        return "GSCC fraction", "0.02"
    if metric == "CEP-fraction":
        return "edge fraction", "0.02"
    if metric.startswith("CoreHD-") or metric in ("CI4", "MinSum"):
        return "vertex fraction", "0.02"
    return "target set (%)", "2 pp"


def write_report(stream, root):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        (
            "graph",
            "comparison",
            "unit",
            "measured",
            "published",
            "difference",
            "tolerance",
            "direction",
            "acceptance_bound",
            "meets_target",
        )
    )
    for name, metric, value, ref, within in compare(root):
        unit, limit = units(metric)
        writer.writerow(
            (
                name,
                metric,
                unit,
                value,
                ref,
                round(value - ref, 10),
                limit,
                direction(metric),
                boundary(metric, ref),
                within,
            )
        )


def selector(metric):
    if metric == "AD/MIND":
        return "MIND"
    if metric == "CI4":
        return "CollectiveInfluence"
    for sep in ("-", "/", "@", "("):
        metric = metric.split(sep, 1)[0]
    return metric


def by_selector(root):
    grouped = {}
    for graph, metric, actual, ref, passed in compare(root):
        grouped.setdefault(selector(metric), []).append((graph, metric, passed))
    return grouped


def write_methods(stream, root):
    small = read(root / "coverage.csv", ["method"])
    comparisons = by_selector(root)
    if not set(comparisons) <= {name for name, in small}:
        raise ValueError("Unrecognized selector in comparison")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        (
            "method",
            "graph",
            "objective",
            "measured",
            "minimum",
            "paper_points",
            "met",
            "missed_points",
            "additional_check",
        )
    )
    for (name,), row in sorted(small.items()):
        cases = comparisons.get(name, [])
        failed = [f"{graph} {metric}" for graph, metric, passed in cases if not passed]
        if not cases:
            source = "independent reference"
        elif name in ("GASC_BA", "GASC_CM", "AdaptiveDegree", "AdaptiveBetweenness"):
            source = "figure estimate"
        elif name == "DNE_MF":
            source = "DNE target (proxy)"
        else:
            source = "publication or release"
        writer.writerow(
            (
                name,
                row["graph"],
                row["objective"],
                row["measured"],
                row["minimum"],
                len(cases),
                len(cases) - len(failed) if cases else "",
                " | ".join(failed),
                source,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, nargs="?", default=Path(__file__).parent / "results"
    )
    parser.add_argument(
        "--methods", action="store_true", help="Summarize evidence per selector"
    )
    args = parser.parse_args()
    (write_methods if args.methods else write_report)(sys.stdout, args.root)

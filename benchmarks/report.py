"""Export every publication comparison, including cases outside tolerance."""

import csv
from pathlib import Path
import sys
from .check import compare
from .quality import direction, limit as boundary


def units(metric):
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


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results"
    write_report(sys.stdout, root)

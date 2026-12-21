"""Export every publication comparison, including cases outside tolerance."""

import csv
from pathlib import Path
import sys
from .check import compare


def units(metric):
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
            "within_tolerance",
        )
    )
    for name, metric, value, ref, within in compare(root):
        unit, limit = units(metric)
        writer.writerow(
            (name, metric, unit, value, ref, round(value - ref, 10), limit, within)
        )


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results"
    write_report(sys.stdout, root)

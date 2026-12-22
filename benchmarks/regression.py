"""Reject worse results than a saved run, even inside publication tolerances."""

import argparse
from math import isclose, isfinite
from pathlib import Path

from .check import read, measurements
from .quality import direction

DEFAULT = Path(__file__).parent / "results"


def observations(root):
    # Compare raw areas here. A better denominator must not penalize other methods.
    areas = read(root / "mind.csv", ["graph"])
    for graph, metric, measured, target in measurements(root):
        yield (graph, metric), (raw_value(areas, graph, metric, measured), target)


def raw_value(areas, graph, metric, measured):
    if metric.endswith("/MIND"):
        area = float(areas[graph,]["mind_auc"])
        return area if metric == "AD/MIND" else area * measured / 100
    return measured


def recorded(root):
    areas = read(root / "mind.csv", ["graph"])
    for key, row in read(root / "published.csv", ["graph", "comparison"]).items():
        yield key, (
            raw_value(areas, *key, float(row["measured"])),
            float(row["published"]),
        )


def regressions(current, previous):
    if set(current) != set(previous):
        raise ValueError("Different benchmark keys")
    for key, (actual, ref) in current.items():
        old, old_ref = previous[key]
        if not all(isfinite(x) and x >= 0 for x in (actual, old)) or ref != old_ref:
            raise ValueError(f"Invalid result or changed paper target for {key}")
        if isclose(actual, old, rel_tol=1e-10, abs_tol=1e-12):
            continue
        # Fewer label errors are an improvement. A value below a certified
        # optimum, on the other hand, cannot be a feasible measurement.
        # AD/MIND has already been converted to the raw MIND area above.
        if key[1] != "AD/MIND" and direction(key[1]) == "higher":
            if actual < old:
                yield key, actual, old
        elif actual > old or (direction(key[1]) == "exact" and actual < ref):
            yield key, actual, old


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--baseline", type=Path, default=DEFAULT)
    args = parser.parse_args()
    current = dict(observations(args.results))
    baseline = dict(recorded(args.baseline))
    failed = list(regressions(current, baseline))
    for (graph, metric), actual, old in failed:
        print(f"REGRESSION {graph} {metric} {actual} vs {old}")
    print(f"{len(failed)} regressions across {len(current)} comparisons")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())

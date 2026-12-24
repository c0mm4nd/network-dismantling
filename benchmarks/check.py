"""Compare recorded results with references and identify reviewed performance gaps."""

import argparse
import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from network_dismantling.selector import selector_id

from .evidence import LITERATURE, evidence, literature_target, selector
from .mind import REFERENCE
from .quality import meets
from .reviewed_gaps import review_note
from .tad import BUDGETS, NETWORKS, REFERENCE_COUNTS
from .tas import METHODS, REFERENCES


def read(path, columns):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keyed = {tuple(row[c] for c in columns): row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"Duplicate measurement in {path}")
    return keyed


def measurements(root):
    auc = read(root / "mind.csv", ["graph"])
    tas = read(root / "tas.csv", ["graph", "method"])
    tad = read(root / "tad.csv", ["graph", "budget_percent"])
    directed = {
        (name, str(percent)): target
        for name in NETWORKS
        for percent, target in zip(BUDGETS, REFERENCE_COUNTS[name], strict=True)
    }
    expected = {
        (name, selector_id(method)): target
        for name, values in REFERENCES.items()
        for method, target in zip(METHODS, values, strict=True)
    }
    if (
        set(auc) != {(n,) for n in REFERENCE}
        or set(tas) != set(expected)
        or set(tad) != set(directed)
    ):
        raise ValueError("Expected one result per configured method and dataset")
    for (name,), row in auc.items():
        ad, mind = float(row["ad_auc"]), float(row["mind_auc"])
        if not (0 < ad < int(row["n"]) and 0 < mind < int(row["n"])):
            raise ValueError(f"Invalid AUC input on {name}")
        observed = 100 * ad / mind
        if (
            not isfinite(observed)
            or observed <= 0
            or not isclose(observed, float(row["measured_ratio"]))
        ):
            raise ValueError(f"Invalid AUC measurement on {name}")
        ref = REFERENCE[name]
        yield name, "AD/MIND", observed, ref
    for (name, method), row in tas.items():
        runs = list(map(float, row["values"].split()))
        if len(runs) != (3 if method in ("SPR", "DCRSSelector") else 1) or not all(
            0 <= x <= 100 for x in runs
        ):
            raise ValueError(f"Missing or invalid {method} measurements for {name}")
        observed = median(runs)
        ref = expected[name, method]
        yield name, method, observed, ref

    for (name, budget), row in tad.items():
        n = NETWORKS[name]
        observed = float(row["gscc"])
        ref = directed[name, budget] / n
        if (
            int(row["removed"]) != round(int(budget) * n / 100)
            or not 0 < observed <= 1
            or not isclose(observed * n, round(observed * n))
            or not isclose(float(row["reference"]), ref)
        ):
            raise ValueError(f"Invalid TAD measurement on {name}")
        yield name, f"TAD@{budget}%", observed, ref

    from . import extended

    yield from extended.compare(root, read, auc)


def compare(root):
    for graph, metric, value, ref in measurements(root):
        yield graph, metric, value, ref, meets(metric, value, ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results", type=Path, nargs="?", default=Path(__file__).parent / "results"
    )
    parser.add_argument(
        "--literature",
        action="store_true",
        help="Only score whole-method table, release, author-code and figure targets",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on all numerical misses, including reviewed performance gaps",
    )
    args = parser.parse_args()
    rows = list(compare(args.results))
    if args.literature:
        rows = [row for row in rows if literature_target(row[1])]
        if not rows:
            raise ValueError("No literature targets")
        for source in LITERATURE:
            outcomes = [r[4] for r in rows if evidence(r[1]) == source]
            print(f"{source} {sum(outcomes)}/{len(outcomes)}")
        methods = {selector(r[1]) for r in rows}
        missed_methods = {selector(r[1]) for r in rows if not r[4]}
        print(
            f"Selectors meeting all literature targets {len(methods - missed_methods)}/{len(methods)}"
        )
    misses = notes = 0
    for graph, method, actual, target, passed in rows:
        if passed:
            continue
        misses += 1
        note = review_note(graph, method, actual, target)
        if note:
            notes += 1
        status = "NOTE" if note and not args.strict else "FAIL"
        detail = f" (method checked against {note})" if note else ""
        print(
            f"{status} {graph} {method} measured {actual:.3f} vs reference {target:.3f}{detail}"
        )
    print(f"{len(rows)-misses}/{len(rows)} meet the one-sided or exact target")
    if notes:
        print(f"{notes} reviewed performance gaps remain outside tolerance")
    return int(misses > 0 if args.strict else misses > notes)


if __name__ == "__main__":
    raise SystemExit(main())

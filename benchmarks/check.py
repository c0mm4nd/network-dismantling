"""Strict publication gates for recorded measurements, independent of pytest."""

import argparse
import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from .mind import REFERENCE
from .tas import METHODS, REFERENCES


def read(path, columns):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keyed = {tuple(row[c] for c in columns): row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"Duplicate measurement in {path}")
    return keyed


def compare(root):
    auc = read(root / "mind.csv", ["graph"])
    tas = read(root / "tas.csv", ["graph", "method"])
    expected = {
        (name, method.__name__): target
        for name, values in REFERENCES.items()
        for method, target in zip(METHODS, values, strict=True)
    }
    if set(auc) != {(n,) for n in REFERENCE} or set(tas) != set(expected):
        raise ValueError("Expected one result per configured method and dataset")
    for (name,), row in auc.items():
        observed = 100 * float(row["ad_auc"]) / float(row["mind_auc"])
        if (
            not isfinite(observed)
            or observed <= 0
            or not isclose(observed, float(row["measured_ratio"]))
        ):
            raise ValueError(f"Invalid AUC measurement on {name}")
        ref = REFERENCE[name]
        yield name, "AD/MIND", observed, ref, abs(observed - ref) <= 0.03 * ref
    for (name, method), row in tas.items():
        runs = list(map(float, row["values"].split()))
        if len(runs) != (3 if method in ("SPR", "DCRSSelector") else 1) or not all(
            0 <= x <= 100 for x in runs
        ):
            raise ValueError(f"Missing or invalid {method} measurements for {name}")
        observed = median(runs)
        ref = expected[name, method]
        yield name, method, observed, ref, abs(observed - ref) <= 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results", type=Path, nargs="?", default=Path(__file__).parent / "results"
    )
    rows = list(compare(parser.parse_args().results))
    failed = 0
    for graph, method, actual, target, passed in rows:
        if not passed:
            failed += 1
            print(
                f"FAIL {graph} {method} measured {actual:.3f} vs published {target:.3f}"
            )
    print(f"{len(rows)-failed}/{len(rows)} within tolerance")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())

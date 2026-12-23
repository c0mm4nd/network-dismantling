"""Check the full curve, before and after optional adjacent exchanges."""

from pathlib import Path
import sys
from statistics import median

import networkx as nx
from network_dismantling.utils.removal_curve import refine_prefixes
from . import schneider, wu
from .check import read


def _refine(graph, order):
    """Stop when no adjacent exchange strictly reduces its affected LCC."""
    while len(order) > 1:
        candidate = refine_prefixes(graph, order, len(order))
        if candidate == order:
            break
        # Each change decreases the integer area under the removal curve.
        order = candidate
    return order


def graphs(cache):
    for source in (schneider.graphs(cache), wu.empirical(cache)):
        for name, g in source:
            yield name, nx.convert_node_labels_to_integers(g)


def baseline(root, name, method):
    if name in wu.REAL:
        records = read(root / f"wu_{method.lower()}.csv", ["graph", "seed"])
        n, _, amh, mhrl = wu.REAL[name]
        return (
            n,
            [wu.score(records[name, str(s)], n) for s in wu.SEEDS],
            mhrl if method == "MHRL" else amh,
        )
    rows = read(root / "schneider.csv", ["graph", "method"])
    row = rows[name, method]
    sizes = {"C.elegans": 297, "Jazz": 198, "David-Copperfield": 112}
    return sizes[name], list(map(float, row["values"].split())), float(row["reference"])


def generate(cache, method):
    root = Path(__file__).parent / "results"
    print("graph,seed,order,lcc,refined,after", flush=True)
    for name, g in graphs(cache):
        _, initial, _ = baseline(root, name, method)
        for seed in wu.SEEDS:
            model = getattr(schneider, method)(max_iterations=4000, random_state=seed)
            order = model.select(g, len(g))
            before = wu.curve(g, order)
            if sum(before) / len(g) ** 2 != initial[seed]:
                raise ValueError("Initial search differs from saved run")
            refined = _refine(g, order)
            after = wu.curve(g, refined)
            print(
                name,
                seed,
                *(" ".join(map(str, s)) for s in (order, before, refined, after)),
                sep=",",
                flush=True,
            )


def scores(root, method, expect):
    rows = read(root / f"wu_{method.lower()}_refined.csv", ["graph", "seed"])
    names = [*schneider.REFERENCES, *wu.REAL]
    expect(rows, ((name, str(seed)) for name in names for seed in wu.SEEDS))
    for name in names:
        n, initial, target = baseline(root, name, method)
        values = []
        for seed in wu.SEEDS:
            row = rows[name, str(seed)]
            if wu.score(row, n) != initial[seed]:
                raise ValueError("Invalid initial robustness")
            refined = dict(order=row["refined"], lcc=row["after"])
            values.append(wu.score(refined, n))
            if any(
                int(a) > int(b)
                for a, b in zip(row["after"].split(), row["lcc"].split(), strict=True)
            ):
                raise ValueError("Worse LCC at an intermediate prefix")
        yield name, median(initial), median(values), target


if __name__ == "__main__":
    generate(Path(sys.argv[1]), sys.argv[2])

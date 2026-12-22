"""Matched-size synthetic checks for Wu et al. Table 3, retaining printed labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
from statistics import median
import sys
import networkx as nx

from . import schneider, wu
from .check import read
from .extended import expect
from .quality import meets

# Table 3, columns AMH and MHRL. ER edge counts come from Table 1.
SYNTHETIC = {
    "BA": (
        (0.345, 0.331),
        (0.383, 0.373),
        (0.405, 0.400),
        (0.416, 0.403),
        (0.438, 0.426),
    ),
    "ER": (
        (0.243, 0.236),
        (0.271, 0.266),
        (0.313, 0.304),
        (0.340, 0.332),
        (0.363, 0.350),
    ),
    "WS": (
        (0.364, 0.351),
        (0.398, 0.386),
        (0.422, 0.403),
        (0.438, 0.423),
        (0.439, 0.431),
    ),
}
ER_EDGES = (1206, 1524, 1826, 2110, 2429)

CONTROL = {
    "BA": (0.403, 0.434, 0.450, 0.455, 0.467),
    "ER": (0.278, 0.309, 0.354, 0.369, 0.394),
    "WS": (0.433, 0.458, 0.459, 0.479, 0.471),
}
METHODS = ("AMH", "MHRL", "Betweenness")


def synthetic(name, seed):
    kind, number = name.split("_")
    i = int(number) - 1
    degree = 8 + 2 * i
    if kind == "BA":
        return nx.barabasi_albert_graph(300, degree // 2, seed=seed)
    if kind == "ER":
        return nx.gnm_random_graph(300, ER_EDGES[i], seed=seed)
    if kind == "WS":
        # The paper does not specify the rewiring probability.
        return nx.watts_strogatz_graph(300, degree, 0.5, seed=seed)
    raise ValueError("Unknown network family")


def cases():
    for kind in SYNTHETIC:
        for i in range(5):
            for seed in wu.SEEDS:
                yield f"{kind}_{i+1}", seed


def run(job):
    name, seed = job
    g = synthetic(name, seed)
    order = schneider.Betweenness().select(g, len(g))
    control = (
        name,
        seed,
        "Betweenness",
        len(g),
        g.size(),
        wu.digest(g),
        " ".join(map(str, order)),
        " ".join(map(str, wu.curve(g, order))),
    )
    return (
        wu.record((name, seed, g), schneider.AMH, 4000),
        wu.record((name, seed, g), schneider.MHRL, 4000),
        control,
    )


def targets(kind, i):
    return (*SYNTHETIC[kind][i], CONTROL[kind][i])


def summarize(path, stream):
    rows = read(path, ["graph", "seed", "method"])
    expect(rows, ((name, str(seed), m) for name, seed in cases() for m in METHODS))
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        (
            "graph",
            "method",
            "median_R",
            "table3",
            "meets_target",
            "opposite_family_reference",
        )
    )
    for kind in SYNTHETIC:
        for i in range(5):
            name = f"{kind}_{i+1}"
            values = {m: [] for m in METHODS}
            for seed in wu.SEEDS:
                g = synthetic(name, seed)
                graph_id = wu.digest(g)
                for m in METHODS:
                    row = rows[name, str(seed), m]
                    if row["sha256"] != graph_id or (int(row["n"]), int(row["m"])) != (
                        len(g),
                        g.size(),
                    ):
                        raise ValueError("Invalid synthetic graph")
                    values[m].append(wu.score(row, len(g)))
            for j, m in enumerate(METHODS):
                actual = median(values[m])
                ref = targets(kind, i)[j]
                other = {"BA": "ER", "ER": "BA"}.get(kind)
                writer.writerow(
                    (
                        name,
                        m,
                        actual,
                        ref,
                        meets(m + "-R", actual, ref),
                        targets(other, i)[j] if other else "",
                    )
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", type=Path)
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize, sys.stdout)
    else:
        print("graph,seed,method,n,m,sha256,order,lcc", flush=True)
        with ProcessPoolExecutor(max_workers=4) as pool:
            for traces in pool.map(run, cases()):
                for row in traces:
                    print(*row, sep=",", flush=True)

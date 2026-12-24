"""Reproduce the README's CPU selection times with python -m benchmarks.selection_time."""

from statistics import median
from time import perf_counter_ns

import networkx as nx
import torch

from network_dismantling.node_selectors import (
    LGD_NA,
    MIND,
    AdaptiveDegree,
    CoreHD,
    Degree,
)
from network_dismantling.selector import selector_id

SIZES = (100, 1_000, 10_000, 20_000)
BUDGET = 5
REPEATS = 5


def measure(selector, graph):
    """Return median milliseconds for a warm select call and residual LCC size."""
    cuts = selector.select(graph, BUDGET)
    if len(set(cuts)) != BUDGET or len(cuts) != BUDGET or not set(cuts) <= graph.nodes:
        raise ValueError("Expected five distinct vertices from the input graph")
    samples = []
    for _ in range(REPEATS):
        start = perf_counter_ns()
        order = selector.select(graph, BUDGET)
        samples.append(perf_counter_ns() - start)
        if order != cuts:
            raise ValueError("Selection changed between runs")
    residual = graph.copy()
    residual.remove_nodes_from(cuts)
    return median(samples) / 1_000_000, max(map(len, nx.connected_components(residual)))


def main():
    torch.set_num_threads(1)
    selectors = [Degree(), AdaptiveDegree(), CoreHD(seed=0), LGD_NA(), MIND()]
    print("nodes,edges,selector,median_ms,lcc")
    for n in SIZES:
        graph = nx.barabasi_albert_graph(n, 2, seed=42)
        for selector in selectors:
            elapsed, size = measure(selector, graph)
            print(
                f"{n},{graph.size()},{selector_id(type(selector))},{elapsed:.3f},{size}",
                flush=True,
            )


if __name__ == "__main__":
    main()

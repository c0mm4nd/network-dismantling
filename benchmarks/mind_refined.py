"""Replay MIND and a fixed-window adjacent-swap pass on the 14 Table 5 graphs."""

import csv
import sys
import networkx as nx
import torch
from scipy.integrate import simpson
from .mind import MIND, REFERENCE, graph
from network_dismantling.utils.removal_curve import refine_prefixes

WINDOW = 8


def curve(g, order):
    h = g.copy()
    sizes = []
    for node in order:
        h.remove_node(node)
        sizes.append(max(map(len, nx.connected_components(h)), default=0))
    return sizes


def run(name):
    g = graph(name)
    n = len(g)
    model = MIND(target_fraction=0.1, allow_self_loops=True)
    raw = model.select(g, n)
    refined = refine_prefixes(g, raw, WINDOW, 0.1 * n)
    before = curve(g, raw)
    after = curve(g, refined)
    if any(a > b for a, b in zip(after, before)) or len(after) > len(before):
        raise ValueError("Worse residual component")

    def area(sizes):
        return simpson([size / n for size in sizes], dx=1)

    return (
        name,
        area(before),
        area(after),
        " ".join(map(str, raw)),
        " ".join(map(str, refined)),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("graph", "original_auc", "refined_auc", "original", "refined"))
    for name in REFERENCE:
        writer.writerow(run(name))
        sys.stdout.flush()

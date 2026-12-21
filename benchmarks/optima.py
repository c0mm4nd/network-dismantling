"""Independent budget curves on finite graphs. These have no paper reference."""

from contextlib import redirect_stdout
import csv
from itertools import combinations
from math import comb
import random
import sys

import networkx as nx
import numpy as np
import torch

from network_dismantling.node_selectors import NetShield
from network_dismantling.directed import StrongPairGreedy
from network_dismantling.edge_selectors import SHEARSelector


def graphs():
    yield "Florentine", nx.convert_node_labels_to_integers(
        nx.florentine_families_graph()
    )
    yield "BA", nx.barabasi_albert_graph(12, 2, seed=7)
    yield "WS", nx.watts_strogatz_graph(12, 4, 0.2, seed=7)


def spectral(g):
    a = nx.to_numpy_array(g, weight=None)

    def score(cuts):
        keep = [v for v in g if v not in cuts]
        return np.linalg.eigvalsh(a[np.ix_(keep, keep)])[-1]

    return score


def mutual_pairs(g):
    a = nx.to_numpy_array(g, dtype=bool)

    def score(cuts):
        reach = a.copy()
        reach[list(cuts), :] = False
        reach[:, list(cuts)] = False
        for i in range(len(g)):
            reach |= reach[:, i, None] & reach[None, i, :]
        return int(np.triu(reach & reach.T, k=1).sum())

    return score


def node_curve(model, g, score):
    order = model.select(g, 3)
    for b in range(1, 4):
        minimum = min(map(score, combinations(g, b)))
        yield b, score(order[:b]), minimum


def edge_curve(model, g):
    order = model.select(g, 3)
    edges = list(g.edges)
    paths = {frozenset(): 0}
    # For each set, the last cut fixes the residual pair count. Optimize the
    # preceding prefix over every choice of that final edge.
    for b in range(1, 4):
        current = {}
        for cuts in combinations(edges, b):
            h = g.copy()
            h.remove_edges_from(cuts)
            pairs = sum(comb(len(c), 2) for c in nx.connected_components(h))
            key = frozenset(cuts)
            current[key] = pairs + min(paths[key - {e}] for e in cuts)
        paths = current
        yield b, model.evaluate_attack_sequence(g, order[:b]), min(paths.values()) / (
            b * comb(len(g), 2)
        )


def measurements():
    for name, g in graphs():
        for row in node_curve(NetShield(), g, spectral(g)):
            yield "NetShield", name, *row
        d = g.to_directed()
        d.remove_edges_from(list(d.edges)[::4])
        for row in node_curve(StrongPairGreedy(), d, mutual_pairs(d)):
            yield "StrongPairGreedy", name, *row
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    model = SHEARSelector()
    with redirect_stdout(sys.stderr):
        model.train(num_episodes=10)
    for name, g in graphs():
        for row in edge_curve(model, g):
            yield "SHEARSelector", name, *row


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["method", "graph", "budget", "measured", "optimum"])
    writer.writerows(measurements())

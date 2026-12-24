"""Compare every public selector with independent finite-graph optima.

These are diagnostic objectives, separate from literature comparisons.
"""

import argparse
import csv
import inspect
import random
import sys
from contextlib import redirect_stdout
from hashlib import sha256
from itertools import combinations
from math import comb, isclose, isfinite
from pathlib import Path

import networkx as nx
import numpy as np
import torch

from network_dismantling import (
    directed,
    spatial,
)
from network_dismantling import edge_selectors as edge
from network_dismantling import node_selectors as node
from network_dismantling.selector import selector_id

from .baselines import checkpoint
from .cache import load
from .tas import NIRM_HASH

NIRM_URL = (
    "https://raw.githubusercontent.com/JiazhengZhang/NIRM/"
    "d6ce63fe5e1cedf50a0baebecc6b2ac3647a70cb/checkpoints/NIRM_onepass.pkl"
)


def nirm_checkpoint(cache):
    path = cache / "NIRM_onepass.pkl"
    load(cache, path.name, NIRM_URL, NIRM_HASH, error="Unexpected NIRM checkpoint")
    return path


def selectors():
    return {
        selector_id(getattr(m, k)): getattr(m, k)
        for m in (node, edge, directed, spatial)
        for k in m.__all__
        if hasattr(getattr(m, k), "select") and not inspect.isabstract(getattr(m, k))
    }


def largest(g):
    return max(map(len, nx.connected_components(g)), default=0)


def residual(g, cut, edges=False):
    h = g.copy()
    if edges:
        for u, v in cut:
            h.remove_edge(u, v)
    else:
        for v in cut:
            h.remove_node(v)
    return h


def fixed(g, label, model, budget, metric, score, edges=False):
    original = g.copy()
    chosen = model.select(g, budget=budget)
    if not nx.utils.graphs_equal(g, original):
        raise ValueError(f"Input graph modified by {model}")
    if not isinstance(chosen, list) or not 0 < len(chosen) <= budget:
        raise ValueError(f"Unexpected number of actions from {model}")
    actual = score(residual(g, chosen, edges))
    candidates = combinations(g.edges if edges else g, len(chosen))
    optimum = min(score(residual(g, c, edges)) for c in candidates)
    return label, metric, len(chosen), actual, optimum


def first_feasible(items, feasible):
    for k in range(len(items) + 1):
        if any(feasible(c) for c in combinations(items, k)):
            return k
    raise ValueError("Infeasible")


def target(model):
    g = nx.convert_node_labels_to_integers(nx.florentine_families_graph())

    def feasible(c):
        return largest(residual(g, c)) <= 5

    cut = (
        model.dismantling_set(g.copy())
        if isinstance(model, node.MinSum)
        else model.select(g.copy(), budget=len(g))
    )
    if not feasible(cut):
        raise ValueError("Missed target size")
    return "Florentine", "cuts for LCC<=5", "", len(cut), first_feasible(g, feasible)


def route(cls):
    g = nx.Graph(
        [(0, 1), (1, 2), (2, 3), (0, 3), (0, 4), (4, 3), (0, 5), (5, 4), (5, 2)]
    )
    path = [0, 1, 2, 3]
    allowed = [e for e in g.edges if e not in list(nx.utils.pairwise(path))]

    def feasible(c):
        return list(nx.all_shortest_paths(residual(g, c, True), 0, 3)) == [path]

    order = cls(0, 3, path).select(g.copy(), budget=len(allowed))
    if not feasible(order):
        raise ValueError("Non-unique shortest path")
    return (
        "six vertices",
        "cuts for unique path",
        "",
        len(order),
        first_feasible(allowed, feasible),
    )


def region(cls):
    g = nx.karate_club_graph()
    # Nine equal cells. Each feasible circle contains one cell's vertices.
    cells = [set(range(i, len(g), 9)) for i in range(9)]
    nx.set_node_attributes(
        g,
        {
            v: ((i % 3 + 0.5) / 3, (i // 3 + 0.5) / 3)
            for i, c in enumerate(cells)
            for v in c
        },
        "pos",
    )
    options = {}
    if cls is spatial.DisintegrationCircleModel:
        options["max_iterations"] = 30
    if cls is spatial.GA_SNDHC:
        options.update(num_generations=20, population_size=20)
    model = cls(num_circles=1, grid_size=3, radius=0.15, **options)
    cut = model.select(g.copy(), budget=len(g))
    if set(cut) not in cells:
        raise ValueError("Invalid region")
    return (
        "Karate (9 cells)",
        "LCC after circle",
        1,
        largest(residual(g, cut)),
        min(largest(residual(g, c)) for c in cells),
    )


def tiles():
    g = nx.grid_2d_graph(4, 4)
    nx.set_node_attributes(g, {v: tuple((x + 0.5) / 4 for x in v) for v in g}, "pos")
    cut = edge.TileDamage(4).select_tiles(g, 1)
    # Edges join adjacent cell centres so each only crosses its endpoint tiles.
    return (
        "4x4 grid",
        "remaining edges",
        1,
        residual(g, cut, True).size(),
        g.size() - max(dict(g.degree()).values()),
    )


def duplex():
    a, b = nx.cycle_graph(9), nx.wheel_graph(9)

    def mutual(h):
        for k in range(len(h), 0, -1):
            for c in combinations(h, k):
                if nx.is_connected(h.subgraph(c)) and nx.is_connected(b.subgraph(c)):
                    return k

    return fixed(
        a, "cycle + wheel", node.MultiplexHDA(b), 2, "largest mutual component", mutual
    )


def run(cls, weights, nirm, *, replay_shear=False):
    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    g = nx.Graph(nx.karate_club_graph().edges)
    if cls in (node.MinSum, node.BruteForce):
        return target(
            node.MinSum(time_horizon=8, tree_break_size=5, reinsertion_size=5)
            if cls is node.MinSum
            else cls(target_fraction=5 / 15)
        )
    if cls is node.MultiplexHDA:
        return duplex()
    if cls is edge.TileDamage:
        return tiles()
    if cls in (
        edge.PathAttackLP,
        edge.PathAttackGreedy,
        edge.EigenScoreCut,
        edge.NaiveEdgeCut,
    ):
        return route(cls)
    if hasattr(spatial, cls.__name__):
        return region(cls)
    if hasattr(directed, cls.__name__):
        # Drop every fourth arc from the bidirected graph to create asymmetry.
        h = nx.florentine_families_graph().to_directed()
        h.remove_edges_from(
            [(u, v) for i, (u, v) in enumerate(list(h.edges)) if i % 4 == 0]
        )
        metric = "GSCC" if cls is directed.TAD else "strong pairs"

        def score(graph):
            sizes = map(len, nx.strongly_connected_components(graph))
            return max(sizes) if cls is directed.TAD else sum(comb(n, 2) for n in sizes)

        model = cls(use_mean_field=False) if cls is directed.DNE else cls()
        return fixed(h, "Florentine (asymmetric)", model, 2, metric, score)
    if cls in (edge.BPDH, edge.BPDHAccurate):
        h = nx.convert_node_labels_to_integers(nx.florentine_families_graph())
        order = cls().select(h.copy(), budget=h.size())
        if not nx.is_forest(residual(h, order, True)):
            raise ValueError("Residual cycles")
        return (
            "Florentine",
            "cuts for forest",
            "",
            len(order),
            h.size() - len(h) + nx.number_connected_components(h),
        )
    if cls in (
        node.CollapsedCore,
        node.WeakNeighbor,
        edge.GreedyCoreCut,
        edge.ShapleyCoreCut,
    ):
        return fixed(
            g,
            "Karate",
            cls(),
            2,
            "2-core size",
            lambda h: len(nx.k_core(h, 2)),
            hasattr(edge, cls.__name__),
        )
    if cls is node.CollapsedTruss:
        return fixed(
            g, "Karate", cls(4), 2, "4-truss vertices", lambda h: len(nx.k_truss(h, 4))
        )
    if cls is node.DistanceCriticalNodes:
        return fixed(
            g,
            "Karate",
            cls(2),
            2,
            "pairs within 2 hops",
            lambda h: sum(
                len(d) - 1 for _, d in nx.all_pairs_shortest_path_length(h, cutoff=2)
            )
            // 2,
        )
    if cls is node.NetShield:
        return fixed(
            g,
            "Karate",
            cls(),
            2,
            "spectral radius",
            lambda h: np.linalg.eigvalsh(nx.to_numpy_array(h))[-1],
        )
    if cls is node.FitnessCentrality:
        return fixed(
            g,
            "Karate",
            cls(),
            2,
            "nonisolated vertices",
            lambda h: len(h) - nx.number_of_isolates(h),
        )
    if cls in (node.GASC_BA, node.GASC_CM):
        args = (
            () if cls is node.GASC_BA else (nx.barabasi_albert_graph(100, 3, seed=42),)
        )
        model = cls(
            *args,
            num_training_networks=16,
            training_epochs=40,
            batch_size=8,
            learning_rate=0.001,
        )
    elif cls is node.NIRM:
        model = cls(nirm)
    elif cls in (node.GDM, node.CoreGDM):
        model = cls(checkpoint=weights)
    elif cls is edge.SHEAR:
        from . import shear_fixture

        model = shear_fixture.load() if replay_shear else shear_fixture.train()
    elif cls is node.FINDER:
        model = cls(training_episodes=10, batch_size=8)
    elif cls is node.DCRS:
        model = cls(device="cpu")
    elif cls in (node.MHRL, node.AMH, edge.CEP):
        model = cls(seed=42)
    elif cls is node.ExplosiveImmunization:
        model = cls(strategy="reverse")
    elif cls is node.AcquaintanceImmunization:
        model = cls(seed=42)
    else:
        model = cls()
    if hasattr(edge, cls.__name__):
        h = nx.convert_node_labels_to_integers(nx.florentine_families_graph())
        return fixed(h, "Florentine", model, 2, "LCC after edge cuts", largest, True)
    return fixed(g, "Karate", model, 2, "LCC after vertex cuts", largest)


def check_result(name, row, observation):
    graph, measure, actions, value, optimum = observation
    if (graph, measure, str(actions)) != (
        row["graph"],
        row["objective"],
        row["actions"],
    ):
        raise ValueError(f"Changed graph, objective or budget for {name}")
    if not isclose(float(row["minimum"]), optimum, abs_tol=1e-8):
        raise ValueError(f"Changed optimum for {name}")
    if (
        not isfinite(value)
        or value < optimum - 1e-8
        or value > float(row["measured"]) + 1e-8
    ):
        raise ValueError(f"{name}: {value} outside [{optimum}, {row['measured']}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--nirm", type=Path, required=True)
    parser.add_argument(
        "--check", type=Path, help="Fail on regressions against a previous coverage CSV"
    )
    args = parser.parse_args()
    if args.check:
        from .check import read

        previous = read(args.check, ["method"])
        if set(previous) != {(k,) for k in selectors()}:
            raise ValueError("Incomplete coverage baseline")
    if sha256(args.nirm.read_bytes()).hexdigest() != NIRM_HASH:
        raise ValueError("Expected the authors' NIRM one-pass checkpoint")
    torch.set_num_threads(1)
    weights = checkpoint(args.cache)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["method", "graph", "objective", "actions", "measured", "minimum", "gap"]
    )
    for name, cls in sorted(selectors().items()):
        print(name, file=sys.stderr, flush=True)
        with redirect_stdout(sys.stderr):
            graph, measure, actions, value, optimum = run(cls, weights, args.nirm)
        writer.writerow(
            [name, graph, measure, actions, value, optimum, value - optimum]
        )
        sys.stdout.flush()
        if args.check:
            check_result(
                name, previous[name,], (graph, measure, actions, value, optimum)
            )

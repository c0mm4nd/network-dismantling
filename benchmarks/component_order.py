"""Cross-check BruteForce against the component order connectivity ILP."""

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from network_dismantling.node_selectors import BruteForce


def cases():
    for limit in (2, 3, 5):
        yield "Florentine", nx.florentine_families_graph(), limit
    for limit in (2, 3):
        yield "Karate", nx.karate_club_graph(), limit
    yield "Davis", nx.davis_southern_women_graph(), 2
    yield "Grid4", nx.grid_2d_graph(4, 4), 3
    yield "Mixed", nx.disjoint_union(nx.cycle_graph(7), nx.complete_graph(6)), 3
    for seed in range(3):
        yield f"BA18-{seed}", nx.barabasi_albert_graph(18, 2, seed=seed), 3
        yield f"ER18-{seed}", nx.fast_gnp_random_graph(18, 4 / 17, seed=seed), 3


def verify(g, cuts, limit):
    h = g.copy()
    for v in cuts:
        if v not in h:
            raise ValueError("Invalid vertex removal")
        h.remove_node(v)
    if any(len(c) > limit for c in nx.connected_components(h)):
        raise ValueError("Component exceeds the limit")
    return len(cuts)


def optimum(g, limit):
    # LIPIcs.IPEC.2016.20, p. 20:11. Each connected (limit+1)-set
    # must contain at least one deleted vertex. Enumerate all constraints.
    groups = {frozenset([v]) for v in g}
    for _ in range(limit):
        groups = {s | {u} for s in groups for v in s for u in g[v] if u not in s}
        if not groups:
            return 0
    nodes = list(g)
    index = {v: i for i, v in enumerate(nodes)}
    columns = [index[v] for s in groups for v in s]
    offsets = np.arange(len(groups) + 1) * (limit + 1)
    matrix = csr_matrix(
        (np.ones(len(columns)), columns, offsets), shape=(len(groups), len(g))
    )
    result = milp(
        np.ones(len(g)),
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, 1, np.inf),
        options={"mip_rel_gap": 0.0},
    )
    if not result.success or result.mip_gap != 0:
        raise ValueError("Unproven component order optimum")
    cuts = [v for v, x in zip(nodes, result.x) if x > 0.5]
    if abs(verify(g, cuts, limit) - result.fun) > 1e-6:
        raise ValueError("Invalid component order optimum")
    return len(cuts)


def compare():
    for name, g, limit in cases():
        model = BruteForce(target_size_ratio=(limit + 0.25) / len(g))
        cost = verify(g, model.select(g, len(g)), limit)
        yield f"{name}-LCC{limit}", "BruteForce-optimum-cost", cost, optimum(g, limit)

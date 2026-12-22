"""Sensitivity of the Karate 3-core experiment to the permutation seed."""

from concurrent.futures import ProcessPoolExecutor
from math import ceil, log

import networkx as nx

from . import shapley

SEEDS = range(30)
WIDTH = 16


def run(seed):
    graph = nx.karate_club_graph()
    samples = ceil(log(nx.k_core(graph, 3).size()) / 0.05**2)
    model = shapley.ShapleyCoreCut(k=3, samples=samples, seed=seed, beam_width=WIDTH)
    beam = " ".join(f"{u}-{v}" for u, v in model.select(graph, 10))
    return (
        seed,
        shapley.trace(graph, seed, False),
        shapley.trace(graph, seed, True),
        beam,
    )


def curve(trace):
    g = nx.karate_club_graph()
    values = []
    for edge in trace.split():
        u, v = map(int, edge.split("-"))
        if not g.has_edge(u, v):
            raise ValueError("Invalid Shapley edge")
        g.remove_edge(u, v)
        values.append(len(nx.k_core(g, 3)))
    if not values or len(values) > 10 or (len(values) < 10 and values[-1]):
        raise ValueError("Invalid Shapley budget")
    return values + [0] * (10 - len(values))


def optimum(g, k, budget):
    """Certify the smallest residual k-core for a small, simple input.

    Binary variables mark peeled vertices, cut edges and oriented dependencies.
    A surviving edge can contribute to peeling its later endpoint if the
    earlier endpoint peels first. Continuous times enforce acyclicity.
    """
    import numpy as np
    from scipy.optimize import milp, Bounds, LinearConstraint
    from scipy.sparse import coo_matrix

    h = nx.convert_node_labels_to_integers(nx.k_core(g, k))
    if not h:
        return 0
    n = len(h)
    edges = list(h.edges)
    m = len(edges)
    peeled = range(n)
    cuts = range(n, n + m)
    arcs = range(n + m, n + 3 * m)
    time = range(n + 3 * m, 2 * n + 3 * m)
    columns = []
    rows = []
    coefficients = []
    upper = []

    def constrain(terms, bound):
        for column, value in terms.items():
            rows.append(len(upper))
            columns.append(column)
            coefficients.append(value)
        upper.append(bound)

    constrain({x: 1 for x in cuts}, budget)
    # Peeling v requires at least degree(v)-k+1 lost neighbors.
    losses = [{peeled[v]: h.degree[v] - k + 1} for v in h]
    for j, (u, v) in enumerate(edges):
        x = cuts[j]
        a, b = arcs[2 * j : 2 * j + 2]
        constrain({x: 1, a: 1, b: 1}, 1)
        for first, last, direction in ((u, v, a), (v, u, b)):
            constrain({direction: 1, peeled[first]: -1}, 0)
            # If active, time(first) + 1 <= time(last).
            constrain({time[first]: 1, time[last]: -1, direction: n}, n - 1)
            losses[last][direction] = -1
            losses[last][x] = -1
    for rule in losses:
        constrain(rule, 0)

    binary = time.start
    matrix = coo_matrix((coefficients, (rows, columns)), shape=(len(upper), time.stop))
    result = milp(
        np.r_[-np.ones(n), np.zeros(time.stop - n)],
        integrality=np.r_[np.ones(binary), np.zeros(n)],
        bounds=Bounds(0, np.r_[np.ones(binary), np.full(n, n - 1)]),
        constraints=LinearConstraint(matrix, -np.inf, upper),
        options={"mip_rel_gap": 0.0},
    )
    if not result.success or result.mip_gap != 0:
        raise ValueError("Unproven core optimum")
    selected = [edge for edge, x in zip(edges, cuts, strict=True) if result.x[x] > 0.5]
    h.remove_edges_from(selected)
    residual = len(nx.k_core(h, k))
    if len(selected) > budget or abs(residual - n - result.fun) > 1e-6:
        raise ValueError("Invalid core optimum")
    return residual


if __name__ == "__main__":
    print("seed,cuts,adaptive,beam", flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(run, SEEDS):
            print(*row, sep=",", flush=True)

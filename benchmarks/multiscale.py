"""Independent heat-kernel calculation for the local multiscale extension."""

from statistics import mean

import networkx as nx
import numpy as np
from scipy.linalg import expm, svdvals
from scipy.special import entr

from network_dismantling.node_selectors import MultiscaleEntanglementCentrality

BUDGET = 6


def cases():
    yield "Florentine", nx.florentine_families_graph()
    yield "Davis", nx.davis_southern_women_graph()
    yield "Karate", nx.karate_club_graph()
    for seed in range(3):
        yield f"BA20-{seed}", nx.barabasi_albert_graph(20, 2, seed=seed)
        yield f"ER20-{seed}", nx.fast_gnp_random_graph(20, 5 / 19, seed=seed)


def kernels(g, times):
    adjacency = nx.to_numpy_array(g)
    laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
    for tau in times:
        yield expm(-tau * laplacian)


def entropy(g, times):
    return sum(
        entr(svdvals(k / k.trace())).sum() / np.log(2) for k in kernels(g, times)
    )


def detach(g, v):
    g.remove_edges_from(list(g.edges(v)))


def gains(g, times):
    base = entropy(g, times)
    scores = {}
    for v in g:
        if g.degree(v):
            h = g.copy()
            detach(h, v)
            scores[v] = entropy(h, times) - base
    return scores


def reference(g, times, adaptive, budget):
    h = g.copy()
    order = []
    scores = gains(h, times)
    while scores and len(order) < budget:
        v = max(scores, key=scores.get)
        order.append(v)
        if adaptive and len(order) < budget:
            detach(h, v)
            scores = gains(h, times)
        else:
            del scores[v]
    return order


def curve(g, times, order):
    h = g.copy()
    values = []
    for v in order:
        if v not in h:
            raise ValueError("Invalid multiscale order")
        h.remove_node(v)
        # Evaluate Eq. 2 on survivors. Detachment applies only when ranking.
        values.extend((k.sum() - k.trace()) / len(h) for k in kernels(h, times))
    return np.asarray(values)


def compare():
    for name, g in cases():
        for times in ((1, 3, 5), (1, 3, 10, 30)):
            for adaptive in (False, True):
                method = MultiscaleEntanglementCentrality(times, adaptive=adaptive)
                order = method.select(g, BUDGET)
                expected = reference(g, times, adaptive, BUDGET)
                if len(order) != BUDGET or len(expected) != BUDGET:
                    raise ValueError("Incomplete multiscale trace")
                actual = curve(g, times, order)
                baseline = curve(g, times, expected)
                if not np.allclose(actual, baseline, atol=1e-9, rtol=0):
                    raise ValueError(
                        f"Invalid multiscale curve on {name} {times} {adaptive} {order} {expected}"
                    )
                mode = "adaptive" if adaptive else "static"
                yield (
                    f"{name}-{mode}-tau{times[-1]}",
                    "MultiscaleEntanglementCentrality-replay-ARI",
                    round(mean(actual), 10),
                    round(mean(baseline), 10),
                )

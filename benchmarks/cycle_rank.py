"""Certify the minimum edge deletion count for the zero 2-core target."""

import networkx as nx

from network_dismantling.edge_selectors import BPDH_Accurate


def cases():
    yield "Karate", nx.karate_club_graph()
    yield "Florentine", nx.florentine_families_graph()
    yield "LesMis", nx.les_miserables_graph()
    yield "Davis", nx.davis_southern_women_graph()
    yield "Grid20", nx.grid_2d_graph(20, 20)
    yield "Mixed", nx.disjoint_union_all(
        [nx.complete_graph(10), nx.cycle_graph(7), nx.path_graph(5), nx.empty_graph(2)]
    )
    for seed in range(3):
        yield f"BA256-{seed}", nx.barabasi_albert_graph(256, 3, seed=seed)
        yield f"ER256-{seed}", nx.fast_gnp_random_graph(256, 6 / 255, seed=seed)


def certify(g, cuts):
    ref = g.size() - len(g) + nx.number_connected_components(g)
    h = g.copy()
    for u, v in cuts:
        if not h.has_edge(u, v):
            raise ValueError("Invalid forest removal")
        h.remove_edge(u, v)
    if not nx.is_forest(h):
        raise ValueError("Invalid forest residual")
    return len(cuts), ref


def compare():
    model = BPDH_Accurate()
    for name, g in cases():
        yield name, "BPDH_Accurate-forest-cost", *certify(g, model.select(g, g.size()))

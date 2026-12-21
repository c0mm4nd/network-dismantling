import networkx as nx

from network_dismantling.node_selectors import WeakNeighbor


def test_prefers_weak_neighbors_over_degree_ties():
    graph = nx.disjoint_union(nx.complete_graph(5), nx.windmill_graph(2, 3))
    graph.add_edges_from((0, i) for i in range(100, 108))
    assert WeakNeighbor().select(graph, 3)[0] == 5
    assert WeakNeighbor(k=4).select(graph, 3) == [0]
    assert graph.degree[0] == 12


def test_stops_outside_core():
    assert WeakNeighbor().select(nx.path_graph(15), 3) == []
    assert len(WeakNeighbor().select(nx.cycle_graph(10), 10)) == 1


def test_incremental_cascades_preserve_all_choices():
    for seed in range(6):
        for k in range(2, 6):
            graph = nx.gnp_random_graph(60, 0.14, seed=seed)
            order = WeakNeighbor(k).select(graph, len(graph))
            rank = {v: i for i, v in enumerate(nx.k_core(graph, k))}
            h = graph
            for cut in order:
                h = nx.k_core(h, k)
                means = nx.average_neighbor_degree(h)
                assert cut == max(h, key=lambda v: (h.degree(v) - means[v], -rank[v]))
                h.remove_node(cut)
            assert not nx.k_core(h, k)

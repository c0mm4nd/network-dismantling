import networkx as nx
import pytest
from network_dismantling.node_selectors import ExplosiveImmunization


@pytest.mark.parametrize("size", [3, 5, 7, 9])
def test_small_batches_terminate_and_split_paths(size):
    selector = ExplosiveImmunization()
    graph = nx.path_graph(size)
    assert selector.select(graph, 1) == [size // 2]
    order = selector.select(graph, size + 1)
    assert len(order) == len(set(order))
    graph.remove_nodes_from(order)
    assert graph.number_of_edges() == 0


def test_recursive_hub_and_leaf_discount():
    selector = ExplosiveImmunization(strategy="reverse", hub_cutoff=3)
    g = nx.Graph([(0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6)])
    degree = selector._effective_degree(g)
    assert degree[0] == 3
    assert degree[1] == 0
    assert degree[4] == 1


def test_reverse_construction_against_connected_components():
    from math import sqrt

    g = nx.karate_club_graph()
    selector = ExplosiveImmunization(strategy="reverse")
    order = selector.select(g, len(g))
    assert set(order) == set(g)
    active = set()
    effective = selector._effective_degree(g)
    for chosen in reversed(order):
        components = list(nx.connected_components(g.subgraph(active)))
        largest = max(map(len, components), default=0)

        def score(v):
            sizes = sorted(
                [len(c) for c in components if c.intersection(g[v])], reverse=True
            )
            if largest < sqrt(len(g)):
                return effective[v] + sum(sqrt(s) - 1 for s in sizes)
            if not sizes or sizes[0] != largest:
                return float("inf")
            return len(sizes) + (sizes[1] if len(sizes) > 1 else 0) / len(g) ** 2

        assert score(chosen) == min(score(v) for v in g if v not in active)
        active.add(chosen)

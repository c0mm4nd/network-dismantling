import networkx as nx
import pytest
from network_dismantling.node_selectors import CoreHD


@pytest.mark.parametrize("seed", range(4))
def test_adaptive_decycling(seed):
    g = nx.gnp_random_graph(50, 0.1, seed=seed)
    for v in CoreHD(seed).decycle(g):
        core = nx.k_core(g, k=2)
        assert core.degree[v] == max(dict(core.degree).values())
        g.remove_node(v)
    assert nx.is_forest(g)


def test_centroid_and_reinsertion():
    model = CoreHD()
    assert model.select(nx.path_graph(11), 1) == [5]
    g = nx.barbell_graph(6, 3)
    chosen = model.dismantling_set(g, 0.4)
    # One deletion leaves at least 14 vertices in at most two components.
    assert len(chosen) == 2
    g.remove_nodes_from(chosen)
    assert max(map(len, nx.connected_components(g))) <= 6

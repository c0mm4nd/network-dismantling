import networkx as nx

from network_dismantling.node_selectors import CIDR, CollectiveInfluence


def test_cidr_matches_rebuilding_each_component():
    graph = nx.karate_club_graph()
    candidates = CollectiveInfluence(l=2).select(graph, 10)
    active = graph.copy()
    active.remove_nodes_from(candidates)
    order = []
    while candidates:

        def cost(v):
            trial = graph.subgraph([*active, v])
            return len(nx.node_connected_component(trial, v))

        node = min(candidates, key=cost)
        candidates.remove(node)
        order.append(node)
        active = graph.subgraph([*active, node])
    assert CIDR(pool_size=10).select(graph, 4) == order[::-1][:4]
    assert len(graph) == 34


def test_cidr_isolates():
    graph = nx.empty_graph(["a", "b", "c"])
    assert CIDR().select(graph, 0) == []
    assert set(CIDR().select(graph, 10)) == set(graph)

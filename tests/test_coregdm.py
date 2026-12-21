import networkx as nx
from network_dismantling.node_selectors import CoreGDM


def test_core_gdm_disconnected_cycles_and_fringe():
    graph = nx.disjoint_union(nx.cycle_graph(5), nx.cycle_graph(3))
    graph.add_edges_from([(1, "leaf"), (2, "leaf2")])
    model = CoreGDM(hidden_dim=8, num_training_networks=2, training_epochs=2)
    a, b = model.select(graph, 2)
    assert {a in range(5), b in range(5)} == {True, False}
    graph.remove_nodes_from([a, b])
    assert nx.is_forest(graph)


def test_coregdm_breaks_trees_by_centroid():
    model = CoreGDM(hidden_dim=8, num_training_networks=1, training_epochs=1)
    graph = nx.path_graph(11)
    assert model.select(graph, 3) == [5, 2, 8]

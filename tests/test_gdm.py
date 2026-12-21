import networkx as nx
import pytest
from network_dismantling.node_selectors import GDM


@pytest.mark.parametrize("graph", [nx.path_graph(8), nx.barbell_graph(4,1), nx.star_graph(7)])
def test_gdm_label_invariance(graph):
    selector=GDM(hidden_dim=8,heads=2,num_training_networks=4,training_epochs=2)
    labels={v:f"vertex {v}" for v in graph}
    expected=[labels[v] for v in selector.select(graph, 3)]
    assert selector.select(nx.relabel_nodes(graph,labels),3)==expected
    assert selector.select(graph,0)==[]

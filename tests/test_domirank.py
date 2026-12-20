import networkx as nx
import numpy as np
import pytest

from network_dismantling.node_selectors import DomiRank


def test_dominance_equilibrium():
    graph = nx.star_graph(4)
    graph[0][1]["weight"] = 33
    model = DomiRank(0.8)
    # The star's minimum eigenvalue is -2.
    a = nx.to_numpy_array(graph, weight=None)
    scores = np.array(list(model.scores(graph).values()))
    np.testing.assert_allclose(scores, 0.4 * a @ (1 - scores))
    assert model.select(graph, 2) == [0, 1]
    assert len(graph) == 5


def test_ties_and_bounds():
    assert DomiRank().select(nx.cycle_graph(5), 3) == [0, 1, 2]
    assert DomiRank().select(nx.empty_graph(["q", 7]), 8) == ["q", 7]
    assert DomiRank().select(nx.path_graph(2), 1) == [0]
    for x in (0, 1, 1.2):
        with pytest.raises(ValueError):
            DomiRank(x)

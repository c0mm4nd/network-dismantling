import networkx as nx
import pytest
from network_dismantling.utils.removal_curve import target_count


@pytest.mark.parametrize("fraction", [0, 0.01, 0.1, 0.25, 0.5, 1])
@pytest.mark.parametrize("seed", [1, 7, 17])
def test_reverse_count_matches_direct_deletions(fraction, seed):
    graph = nx.gnp_random_graph(20, 0.12, seed=seed)
    order = sorted(graph, key=graph.degree.__getitem__, reverse=True)
    trial = graph.copy()
    for i in range(len(graph) + 1):
        if max(map(len, nx.connected_components(trial)), default=0) <= fraction * len(
            graph
        ):
            break
        trial.remove_node(order[i])
    assert target_count(graph, order, fraction) == i


def test_bad_order_rejected():
    with pytest.raises(ValueError):
        target_count(nx.path_graph(3), [0, 0, 2])


@pytest.mark.parametrize("seed", range(5))
def test_reinsertion_feasible_and_inclusion_minimal(seed):
    from network_dismantling.utils.removal_curve import reinsert

    g = nx.barabasi_albert_graph(50, 2, seed=seed)
    order = list(g)
    refined = reinsert(g, order, 0.2)
    assert len(refined) <= target_count(g, order, 0.2)

    def largest(cut):
        h = g.copy()
        h.remove_nodes_from(cut)
        return max(map(len, nx.connected_components(h)), default=0)

    assert largest(refined) <= 10
    for v in refined:
        assert largest(set(refined) - {v}) > 10

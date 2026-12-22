import networkx as nx
import pytest

from network_dismantling import NetworkDismantler
from network_dismantling.node_selectors import CollapsedCore
from network_dismantling.operators import NodeRemovalOperator


def test_followers_are_not_charged():
    graph = nx.disjoint_union(nx.complete_graph(4), nx.cycle_graph(8))
    graph.add_edge(0, "leaf")
    after, removed = NetworkDismantler(
        CollapsedCore(2), NodeRemovalOperator()
    ).dismantle(graph, 1)
    assert removed[0] in range(4, 12)
    assert len(after) == 12 and len(nx.k_core(after, 2)) == 4
    assert len(graph) == 13


def test_empty_core_and_threshold():
    assert CollapsedCore().select(nx.Graph(), 2) == []
    assert CollapsedCore().select(nx.path_graph(8), 5) == []
    assert len(CollapsedCore(3).select(nx.complete_graph(4), 5)) == 1
    with pytest.raises(ValueError):
        CollapsedCore(0)


@pytest.mark.parametrize("paper_order", [False, True])
@pytest.mark.parametrize("k", [1, 2, 3, 4, 6])
def test_every_step_against_exhaustive_peeling(paper_order, k):
    for seed in range(32):
        g = nx.gnp_random_graph(12, (seed % 10) / 10, seed=seed)
        g = nx.relabel_nodes(g, {0: "a", 2: (3, 4)})
        original = g.copy()
        current = nx.k_core(g, k)
        initial_order = list(current)
        budget = seed % 7
        cuts = CollapsedCore(k, paper_order=paper_order).select(g, budget)
        assert nx.utils.graphs_equal(original, g)
        for cut in cuts:
            trials = {}
            # NetworkX may reorder a small residual subgraph by set iteration.
            for v in initial_order:
                if v not in current:
                    continue
                h = current.copy()
                h.remove_node(v)
                trials[v] = nx.k_core(h, k) if h else h
            best = min(trials, key=lambda v: len(trials[v]))
            assert len(trials[cut]) == len(trials[best])
            if not paper_order:
                assert cut == best
            current = trials[cut]
        assert len(cuts) == budget or not current

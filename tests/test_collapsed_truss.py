import networkx as nx
import pytest

from network_dismantling.node_selectors import CollapsedTruss


def test_selects_vertex_shared_by_triangles():
    graph = nx.windmill_graph(4, 3)
    graph.add_edges_from((1, i) for i in range(30, 50))
    assert CollapsedTruss().select(graph, 4) == [0]
    assert len(graph) == 29
    assert CollapsedTruss(k=4).select(graph, 4) == []


def test_truss_budget_and_support():
    assert CollapsedTruss().select(nx.cycle_graph(6), 1) == []
    assert len(CollapsedTruss(4).select(nx.complete_graph(5), 10)) == 2
    with pytest.raises(ValueError):
        CollapsedTruss(2)


@pytest.mark.parametrize("paper_order", [False, True])
@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_every_step_against_exhaustive_peeling(paper_order, k):
    for seed in range(32):
        g = nx.gnp_random_graph(12, (seed % 10) / 10, seed=seed)
        g = nx.relabel_nodes(g, {0: "a", 2: (3, 4)})
        original = g.copy()
        current = nx.k_truss(g, k)
        initial_order = list(current)
        budget = seed % 7
        cuts = CollapsedTruss(k, paper_order=paper_order).select(g, budget)
        assert nx.utils.graphs_equal(original, g)
        for cut in cuts:
            trials = {}
            # NetworkX may reorder a small residual subgraph by set iteration.
            for v in initial_order:
                if v not in current:
                    continue
                h = current.copy()
                h.remove_node(v)
                trials[v] = nx.k_truss(h, k) if h else h
            best = min(trials, key=lambda v: len(trials[v]))
            assert len(trials[cut]) == len(trials[best])
            if not paper_order:
                assert cut == best
            current = trials[cut]
        assert len(cuts) == budget or not current

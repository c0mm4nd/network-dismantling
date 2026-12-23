"""Compare sparse TAD inference with the authors' matrix and ranking rules."""

from benchmarks.tad_refined import refine_order
import networkx as nx
import numpy as np
import pytest
from scipy.sparse.linalg import lsmr

from network_dismantling.directed import TAD


@pytest.mark.parametrize("seed", [7, 19, 31])
def test_reference_solver(seed):
    g = nx.gnp_random_graph(20, 0.22, directed=True, seed=seed)
    g = nx.relabel_nodes(g, lambda v: f"v{v}")
    g.add_node("isolated")
    a = nx.to_numpy_array(g)
    h = lsmr(np.diag(a.sum(0) + a.sum(1)) - a - a.T, a.sum(0) - a.sum(1))[0]
    delta = h[:, None] - h[None, :]
    w = a * (delta > 0) * (1 + delta) ** 2
    scores = w.sum(0) + w.sum(1)
    selector = TAD(reference_solver=True)
    assert list(selector.scores(g, reference_solver=True).values()) == pytest.approx(
        scores
    )
    # Small solver differences can reorder equal scores.
    order = selector.select(g, len(g))
    assert set(order) == set(g)
    assert selector.select(g, 5) == order[:5]
    by_node = dict(zip(g, scores))
    assert [by_node[v] for v in order] == pytest.approx(sorted(scores, reverse=True))


def test_tad_reference_ties():
    g = nx.cycle_graph(8, create_using=nx.DiGraph)
    assert (
        TAD(reference_solver=True).select(g, 3)
        == np.argsort(np.zeros(len(g)))[::-1][:3].tolist()
    )
    assert TAD().select(g, 3) == [0, 1, 2]


@pytest.mark.parametrize("seed", range(10))
def test_adjacent_sweep_protects_every_prefix(seed):
    g = nx.relabel_nodes(nx.gnp_random_graph(18, 0.2, seed=seed, directed=True), str)
    order = TAD().select(g, 13)
    before = order.copy()
    refined = refine_order(g, order)
    assert before == order
    assert sorted(refined) == sorted(order)

    def largest(nodes):
        h = g.copy()
        h.remove_nodes_from(nodes)
        return max(map(len, nx.strongly_connected_components(h)))

    for i in range(len(order) + 1):
        assert largest(refined[:i]) <= largest(order[:i])


def test_sweep_rejects_invalid_vertices_and_keeps_ties():
    g = nx.DiGraph([(0, 1), (1, 2)])
    assert refine_order(g, [1, 0, 2]) == [1, 0, 2]
    assert refine_order(g, []) == []
    for invalid in [[0, 0], [0, 4]]:
        with pytest.raises(ValueError):
            refine_order(g, invalid)

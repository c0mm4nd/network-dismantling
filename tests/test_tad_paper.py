"""Compare sparse TAD inference with the authors' matrix and ranking rules."""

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

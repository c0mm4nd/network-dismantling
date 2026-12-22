"""Recompute the diffusion diagnostic without calling selector score functions."""

from pathlib import Path
import networkx as nx
import numpy as np
import pytest

from benchmarks.check import read
from benchmarks.diffusion import TIMES
from benchmarks.review import graph


@pytest.mark.parametrize(
    "method", ["EntanglementCentrality", "MultiscaleEntanglementCentrality"]
)
def test_heat_trace_at_every_budget(method):
    data = Path(__file__).parents[1] / "benchmarks/results/diffusion.csv"
    rows = read(data, ["method", "tau", "removed"])
    assert len(rows) == 2 * len(TIMES) * 3
    g = graph("dimacs10-celegansneural")
    for tau in map(str, TIMES):
        order = rows[method, tau, "30"]["cuts"].split()
        assert len(set(order)) == len(order) == 30
        if method.startswith("Multiscale"):
            assert order == rows[method, "1", "30"]["cuts"].split()
        for count in (0, 15, 30):
            row = rows[method, tau, str(count)]
            assert row["cuts"].split() == order[:count]
            h = g.copy()
            h.remove_nodes_from(order[:count])
            assert len(h) == 297 - count
            a = nx.to_numpy_array(h, weight=None)
            spectrum = np.linalg.eigvalsh(np.diag(a.sum(axis=1)) - a)
            assert float(row["ari"]) == pytest.approx(
                1 - np.exp(-float(tau) * spectrum).mean(), abs=1e-10
            )


def test_detachment_on_weighted_parallel_edges():
    from network_dismantling.node_selectors import EntanglementCentrality

    g = nx.MultiGraph()
    g.add_weighted_edges_from(
        [("a", "b", 0.25), ("a", "b", 0.75), ("c", "b", 2.5), ("a", "c", 4)]
    )
    g.add_node("isolated")
    model = EntanglementCentrality(1.3)
    gains = model.gains(g)
    assert set(gains) == {"a", "b", "c"}
    for v, gain in gains.items():
        h = g.copy()
        h.remove_edges_from(list(h.edges(v, keys=True)))
        assert gain == pytest.approx(
            model._compute_von_neumann_entropy(h)
            - model._compute_von_neumann_entropy(g),
            abs=1e-12,
        )


def test_flow_replay_uses_surviving_population():
    from benchmarks.flow import graph, traces
    from network_dismantling.node_selectors import EntanglementCentrality

    g = graph("ER", 7)
    cuts = tuple(range(64))
    result = traces("ER", 7, cuts)
    g.remove_nodes_from(cuts)
    assert result[3, 64] == pytest.approx(
        EntanglementCentrality(3).compute_ari(g), abs=1e-10
    )

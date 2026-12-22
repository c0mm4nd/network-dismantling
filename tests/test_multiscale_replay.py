import networkx as nx
import numpy as np
import pytest

from benchmarks import multiscale
from benchmarks.quality import meets
from benchmarks.report import evidence
from network_dismantling.node_selectors import (
    EntanglementCentrality,
    MultiscaleEntanglementCentrality,
)


def test_subnormal_entropy_after_normalization():
    # exp(-745) is the smallest subnormal on IEEE binary64 machines.
    with np.errstate(divide="raise", invalid="raise", under="ignore"):
        entropy = EntanglementCentrality(1)._entropy(np.array([0.0, 0.0, 745.0]))
    assert entropy == pytest.approx(1.0)


def test_empty_times():
    with pytest.raises(ValueError, match="diffusion time"):
        MultiscaleEntanglementCentrality(iter(()))


@pytest.mark.parametrize("times", [(1, 3, 5), (1, 3, 10, 30)])
@pytest.mark.parametrize("adaptive", [True, False])
def test_check_all_candidates(times, adaptive):
    g = nx.disjoint_union(nx.path_graph(5), nx.cycle_graph(4))
    g.add_node("isolate")
    g.add_edge(0, 3, weight=0.25)
    original = g.copy()
    model = MultiscaleEntanglementCentrality(iter(times), adaptive=adaptive)
    order = model.select(g, len(g))
    assert model.tau_values == times
    assert nx.utils.graphs_equal(g, original)
    scores = multiscale.gains(g, times)
    assert model.gains(g) == pytest.approx(scores, abs=1e-10)
    for v in order:
        assert scores[v] == pytest.approx(max(scores.values()), abs=1e-10)
        if adaptive:
            multiscale.detach(g, v)
            scores = multiscale.gains(g, times)
            assert model.gains(g) == pytest.approx(scores, abs=1e-10)
        else:
            del scores[v]
    assert not scores


def test_independent_multiscale_curves():
    with np.errstate(divide="raise", invalid="raise"):
        rows = list(multiscale.compare())
    assert len({name for name, *_ in rows}) == 36
    for _, metric, actual, ref in rows:
        assert evidence(metric) == "independent numerical replay"
        assert actual == pytest.approx(ref, abs=1e-9)
        assert not meets(metric, ref + 1e-7, ref)


def test_malformed_or_wrong_trace_rejected(monkeypatch):
    with pytest.raises(ValueError, match="Invalid"):
        multiscale.curve(nx.path_graph(4), [1], [1, 1])
    monkeypatch.setattr(
        MultiscaleEntanglementCentrality, "select", lambda self, g, n: list(g)[:n]
    )
    with pytest.raises(ValueError, match="Invalid multiscale curve"):
        next(multiscale.compare())

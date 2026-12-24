"""Paper-level checks for the 2026 node selectors."""

import networkx as nx
import numpy as np
import pytest
import torch

from network_dismantling import NetworkDismantler
from network_dismantling.directed import TAD
from network_dismantling.node_selectors import LGDNA, MIND
from network_dismantling.operators import NodeRemovalOperator


@pytest.mark.parametrize("selector", [LGDNA(), MIND(), TAD()])
def test_selector_contract(selector):
    directed = isinstance(selector, TAD)
    graph = nx.path_graph(["left", 7, ("middle", 1), -2, "right"])
    if directed:
        graph = graph.to_directed()
    original = graph.copy()
    assert selector.select(graph, 0) == []
    with pytest.raises(ValueError):
        selector.select(graph, -1)
    assert selector.select(type(graph)(), 1) == []
    after, selected = NetworkDismantler(selector, NodeRemovalOperator()).dismantle(
        graph, num_elements=20
    )
    assert len(after) == 0
    assert len(selected) == len(set(selected)) == len(graph)
    assert selector.select(graph, 2) == selected[:2]
    assert nx.utils.graphs_equal(graph, original)
    for invalid in (
        nx.Graph() if directed else nx.DiGraph(),
        nx.MultiDiGraph() if directed else nx.MultiGraph(),
        type(graph)([(1, 1)]),
    ):
        with pytest.raises(nx.NetworkXNotImplemented):
            selector.select(invalid, 1)


@pytest.mark.parametrize("rule", ["RA2", "CND", "RA2num"])
def test_lgdna_matches_dynamic_matrix_formulation(rule):
    graph = nx.karate_club_graph()
    selected = LGDNA(rule).select(graph, 9)
    for node in selected:
        # ICLR paper, section 4.5, using the binary adjacency matrix.
        a = nx.to_numpy_array(graph, weight=None)
        common = a * (a @ a)
        external = a * (a.sum(axis=1)[:, None] - common - a)
        numerator = (1 + external) * (1 + external.T)
        if rule == "CND":
            numerator = np.ones_like(a)
        weights = a * numerator
        if rule != "RA2num":
            weights /= 1 + common
        scores = weights.sum(axis=1)
        assert scores[list(graph).index(node)] == pytest.approx(scores.max())
        graph.remove_node(node)


def test_invalid_options():
    with pytest.raises(ValueError):
        LGDNA("unknown")
    with pytest.raises(ValueError):
        MIND(target_fraction=-0.1)


def test_mind_published_policy():
    # Single-graph SACPolicy logits from the authors' mind.ckpt for path_graph(7).
    state = torch.random.get_rng_state()
    selector = MIND()
    with torch.inference_mode():
        logits = selector.policy(nx.path_graph(7))
    expected = [-69.513626, -36.195145, -30.225557, -41.160675]
    torch.testing.assert_close(
        logits, torch.tensor(expected + expected[-2::-1]), rtol=1e-4, atol=1e-4
    )
    assert selector.select(nx.karate_club_graph(), 3) == [32, 33, 1]
    assert torch.equal(state, torch.random.get_rng_state())


def test_mind_threshold_only_counts_selected_nodes():
    graph = nx.star_graph(10)
    graph.add_node("isolate")
    after, removed = NetworkDismantler(
        MIND(target_fraction=0.1), NodeRemovalOperator()
    ).dismantle(graph, 6)
    assert removed == [0]
    assert len(after) == 11 and "isolate" in after
    assert len(MIND().select(graph, 6)) == 6


def test_tad_back_links_and_independent_components():
    graph = nx.DiGraph([(0, 1), (1, 2), (2, 0), (0, 2), (3, 4)])
    graph.add_node(5)
    # h = (0, 0.2, 0.4) up to a shift, so 2 -> 0 is the only backward arc.
    assert TAD.scores(graph) == pytest.approx(
        {0: 1.96, 1: 0, 2: 1.96, 3: 0, 4: 0, 5: 0}
    )
    assert TAD().select(graph, 2) == [0, 2]
    # Equal heights do not satisfy the strict inequality.
    assert not any(TAD.scores(nx.cycle_graph(5, create_using=nx.DiGraph)).values())


def test_tad_matches_dense_least_squares():
    graph = nx.gnp_random_graph(25, 0.2, seed=19, directed=True)
    a = nx.to_numpy_array(graph)
    laplacian = np.diag(a.sum(0) + a.sum(1)) - a - a.T
    h = np.linalg.lstsq(laplacian, a.sum(0) - a.sum(1), rcond=None)[0]
    drop = h[:, None] - h[None, :]
    contributions = a * (drop > 1e-10) * (1 + drop) ** 2
    expected = contributions.sum(0) + contributions.sum(1)
    assert list(TAD.scores(graph).values()) == pytest.approx(expected)


@pytest.mark.parametrize("rule", ["CND", "RA2", "RA2num"])
def test_geometry_incremental_matches_full_recalculation(rule):
    for seed in range(4):
        g = nx.gnp_random_graph(52, 0.21, seed=seed)
        model = LGDNA(rule)
        for cut in model.select(g, len(g)):
            scores = model._strengths(g)
            assert cut == max(g, key=scores.get)
            g.remove_node(cut)


@pytest.mark.parametrize("rule", ["CND", "RA2", "RA2num"])
def test_geometry_college_messages(rule):
    from pathlib import Path
    from benchmarks import geometry
    from benchmarks.check import read
    from benchmarks.baselines import auc

    g = geometry.graph("opsahl-ucsocial")
    measured = auc(g, LGDNA(rule)) / len(g)
    prior = read(Path(geometry.__file__).parent / "results" / "geometry.csv", ["rule"])
    saved = geometry.auc(list(map(int, prior[rule,]["sizes"].split())))
    assert 0 < measured <= saved + 1e-10
    assert measured <= geometry.TARGETS[rule] * 1.03

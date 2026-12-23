import os
from pathlib import Path

import networkx as nx
import pytest

from benchmarks import finder_nd
from benchmarks.baselines import order_auc
from benchmarks.check import read
from benchmarks.extended import expect
from network_dismantling.node_selectors import FINDER

RESULTS = Path(finder_nd.__file__).parent / "results"


def test_released_finder_verifies_weights(tmp_path):
    bad = tmp_path / "data"
    bad.write_bytes(b"wrong version")
    with pytest.raises(ValueError, match="78000"):
        FINDER(checkpoint=bad)
    with pytest.raises(ValueError, match="either"):
        FINDER(checkpoint=bad, pre_trained=True)


def test_released_finder_alone_meets_targets():
    areas = read(RESULTS / "mind.csv", ["graph"])
    for name, auc in finder_nd.scores(RESULTS, read, expect):
        relative = 100 * auc / float(areas[name,]["mind_auc"])
        assert relative <= finder_nd.TARGETS[name] * 1.03


@pytest.fixture(scope="module")
def model():
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE for checkpoint replay")
    return FINDER(checkpoint=finder_nd.checkpoint(Path(cache)))


@pytest.mark.parametrize("name", finder_nd.TARGETS)
def test_released_finder_replay(model, name):
    graph = finder_nd.graph(name)
    saved = read(RESULTS / "finder_nd.csv", ["graph"])[name,]["cuts"].split()
    actual = model.select(graph, len(graph))
    assert set(actual) == set(graph) and len(actual) == len(graph)
    assert model.select(graph, 4) == saved[:4]
    # Floating point ties can change late cuts across BLAS implementations.
    assert order_auc(graph, actual) <= 1.03 * order_auc(graph, saved)


def test_released_finder_isolates_labels_and_budget(model):
    graph = nx.Graph()
    graph.add_nodes_from(["isolated", 5, "hub", 9])
    graph.add_edges_from([(5, "hub"), (9, "hub")])
    assert model.select(graph, 0) == []
    order = model.select(graph, 10)
    assert model.select(graph, 1) == order[:1]
    assert order[0] != "isolated"
    assert len(order) == len(graph) and set(order) == set(graph)
    assert model.select(nx.empty_graph(["a", "b"]), 1) == ["a"]
    assert graph.size() == 2
    with pytest.raises(ValueError, match="inference-only"):
        model.load_model("unused")


def test_training_environment_features_and_reward():
    from network_dismantling.node_selectors.finder import NetworkEnvironment

    env = NetworkEnvironment(nx.path_graph(3), target_lcc_ratio=0.5)
    initial = env.get_state()
    assert initial["node_features"][:, 0].tolist() == pytest.approx([1 / 3, 2 / 3, 1 / 3])
    state, reward, done = env.step(1)
    assert state["node_list"] == [0, 2]
    assert state["lcc_size"] == 1
    assert reward == pytest.approx(1 + 2 / 3)
    assert done


def test_training_environment_terminal_state():
    from network_dismantling.node_selectors.finder import NetworkEnvironment

    env = NetworkEnvironment(nx.path_graph(1))
    state, reward, done = env.step(0)
    assert done and reward == 2
    assert state["node_features"].size == 0
    assert state["node_list"] == [] and state["lcc_size"] == 0

"""The exported name, historical result ID and old keyword are separate contracts."""

import inspect
from importlib import import_module
from typing import get_type_hints

import networkx as nx
import pytest

from network_dismantling import directed, edge_selectors, node_selectors, spatial
from network_dismantling.selector import selector_id


@pytest.mark.parametrize(
    "package,name,old_name,keyword",
    [
        (directed, "DNE", None, "num_nodes"),
        (directed, "DNE_MF", None, "num_nodes"),
        (directed, "StrongPairGreedy", None, "num_nodes"),
        (directed, "TAD", None, "num_nodes"),
        (edge_selectors, "BPDH", None, "num_edges"),
        (edge_selectors, "BPDHAccurate", "BPDH_Accurate", "num_edges"),
        (edge_selectors, "CEP", None, "num_edges"),
        (edge_selectors, "EigenScoreCut", "EigenScoreCutSelector", "num_edges"),
        (edge_selectors, "GirvanNewman", None, "num_edges"),
        (edge_selectors, "GreedyCoreCut", None, "num_edges"),
        (edge_selectors, "LaplacianEdgeDismantling", None, "num_edges"),
        (edge_selectors, "NaiveEdgeCut", "NaiveEdgeCutSelector", "num_edges"),
        (edge_selectors, "PathAttackLP", "PathAttackLPSelector", "num_edges"),
        (edge_selectors, "PathAttackGreedy", "PathAttackGreedySelector", "num_edges"),
        (edge_selectors, "ShapleyCoreCut", None, "num_edges"),
        (edge_selectors, "SHEAR", "SHEARSelector", "num_edges"),
        (edge_selectors, "TileDamage", None, "num_edges"),
        (node_selectors, "AcquaintanceImmunization", None, "num_nodes"),
        (node_selectors, "AdaptiveDegree", None, "num_nodes"),
        (node_selectors, "AdaptiveBetweenness", None, "num_nodes"),
        (node_selectors, "APTA", None, "num_nodes"),
        (node_selectors, "BruteForce", None, "num_nodes"),
        (node_selectors, "Betweenness", None, "num_nodes"),
        (node_selectors, "Degree", None, "num_nodes"),
        (node_selectors, "CIDR", None, "num_nodes"),
        (node_selectors, "CollapsedCore", None, "num_nodes"),
        (node_selectors, "CollapsedTruss", None, "num_nodes"),
        (node_selectors, "CommunityBridge", None, "num_nodes"),
        (node_selectors, "DCRS", "DCRSSelector", "num_elements"),
        (node_selectors, "DistanceCriticalNodes", None, "num_nodes"),
        (node_selectors, "DomiRank", None, "num_nodes"),
        (node_selectors, "EntanglementCentrality", None, "num_nodes"),
        (node_selectors, "MultiscaleEntanglementCentrality", None, "num_nodes"),
        (node_selectors, "FINDER", None, "num_nodes"),
        (node_selectors, "FitnessCentrality", None, "num_nodes"),
        (node_selectors, "GASC_BA", None, "num_nodes"),
        (node_selectors, "GASC_CM", None, "num_nodes"),
        (node_selectors, "GDM", None, "num_nodes"),
        (node_selectors, "CoreGDM", None, "num_nodes"),
        (node_selectors, "GND", None, "num_nodes"),
        (node_selectors, "CoreHD", None, "num_nodes"),
        (node_selectors, "CollectiveInfluence", None, "num_nodes"),
        (node_selectors, "ExplosiveImmunization", None, "num_nodes"),
        (node_selectors, "LGD_NA", "LGDNA", "num_nodes"),
        (node_selectors, "MHRL", None, "num_nodes"),
        (node_selectors, "AMH", None, "num_nodes"),
        (node_selectors, "MinSum", None, "num_nodes"),
        (node_selectors, "MIND", None, "num_nodes"),
        (node_selectors, "MultiplexHDA", None, "num_nodes"),
        (node_selectors, "NetShield", None, "num_nodes"),
        (node_selectors, "NIRM", None, "num_nodes"),
        (node_selectors, "SPR", None, "num_nodes"),
        (node_selectors, "WeakNeighbor", None, "num_nodes"),
        (spatial, "DisintegrationCircleModel", None, "num_nodes"),
        (spatial, "GA_SNDHC", None, "num_nodes"),
        (spatial, "RegionCentralityRSD", None, "num_nodes"),
        (spatial, "RegionCentralityRSE", None, "num_nodes"),
    ],
)
def test_selector_api(package, name, old_name, keyword):
    cls = getattr(package, name)
    original = old_name or name
    assert getattr(package, original) is cls
    assert getattr(import_module(cls.__module__), original) is cls
    assert selector_id(cls) == original
    assert package.__all__.count(name) == 1
    if old_name:
        assert old_name not in package.__all__
    edge = package is edge_selectors
    base = edge_selectors.EdgeSelector if edge else node_selectors.NodeSelector
    assert issubclass(cls, base)
    assert list(inspect.signature(cls.select).parameters) == ["self", "G", "budget"]
    assert get_type_hints(cls.select)["return"] == get_type_hints(base.select)["return"]

    # The boundary checks must finish before training or checkpoint access.
    model = object.__new__(cls)
    graph = nx.path_graph(3)
    if package is directed:
        graph = graph.to_directed()
    original_graph = graph.copy()
    assert model.select(G=graph, budget=0) == []
    assert model.select(type(graph)(), budget=2) == []
    if edge:
        assert model.select(nx.empty_graph(3), budget=2) == []
    if name != "MinSum":
        assert model.select(graph, 0) == model.select(graph, **{keyword: 0}) == []
    for invalid in (None, 1.0, True, "2"):
        with pytest.raises(TypeError):
            model.select(graph, budget=invalid)
    with pytest.raises(ValueError):
        model.select(graph, -1)
    with pytest.raises(ValueError):
        model.select(graph, **{keyword: -1})
    with pytest.raises(TypeError):
        model.select(graph, budget=1, **{keyword: 1})
    with pytest.raises(TypeError):
        model.select(graph, 1, **{keyword: 1})
    assert nx.utils.graphs_equal(graph, original_graph)


def test_random_state_for_cep():
    cls = edge_selectors.CEP
    model = cls(random_state=7)
    assert model.seed == cls(seed=7).random_state == 7
    model.random_state = 4
    assert model.seed == 4
    with pytest.raises(TypeError):
        cls(random_state=7, seed=7)


def test_dismantling_threshold_for_cep():
    cls = edge_selectors.CEP
    model = cls(dismantling_threshold=0.25)
    assert (
        model.target_fraction == cls(target_fraction=0.25).dismantling_threshold == 0.25
    )
    model.dismantling_threshold = 0.25 / 2
    assert model.target_fraction == 0.25 / 2
    with pytest.raises(TypeError):
        cls(dismantling_threshold=0.25, target_fraction=0.25)


def test_target_size_ratio_for_bruteforce():
    cls = node_selectors.BruteForce
    model = cls(target_size_ratio=0.25)
    assert model.target_fraction == cls(target_fraction=0.25).target_size_ratio == 0.25
    model.target_size_ratio = 0.25 / 2
    assert model.target_fraction == 0.25 / 2
    with pytest.raises(TypeError):
        cls(target_size_ratio=0.25, target_fraction=0.25)


def test_dcrs_model_is_separate():
    from torch import nn

    from network_dismantling.node_selectors.dcrs import DCRS

    assert issubclass(DCRS, nn.Module)
    assert DCRS is not node_selectors.DCRS


def test_max_iter_for_fitnesscentrality():
    cls = node_selectors.FitnessCentrality
    model = cls(max_iter=7)
    assert model.max_iterations == cls(max_iterations=7).max_iter == 7
    model.max_iter = 4
    assert model.max_iterations == 4
    with pytest.raises(TypeError):
        cls(max_iter=7, max_iterations=7)


def test_corehd_fraction_alias():
    model = node_selectors.CoreHD()
    graph = nx.path_graph(8)
    assert model.dismantling_set(graph, target_fraction=0.25) == model.dismantling_set(
        graph, fraction=0.25
    )
    with pytest.raises(TypeError):
        model.dismantling_set(graph, target_fraction=0.25, fraction=0.25)


def test_random_state_for_mhrl():
    cls = node_selectors.MHRL
    instance = cls()
    assert instance.Q_table is instance.q_table
    model = cls(random_state=7)
    assert model.seed == cls(seed=7).random_state == 7
    model.random_state = 4
    assert model.seed == 4
    with pytest.raises(TypeError):
        cls(random_state=7, seed=7)


def test_random_state_for_amh():
    cls = node_selectors.AMH
    model = cls(random_state=7)
    assert model.seed == cls(seed=7).random_state == 7
    model.random_state = 4
    assert model.seed == 4
    with pytest.raises(TypeError):
        cls(random_state=7, seed=7)


def test_min_sum_explicit_zero_and_full_order():
    from network_dismantling import NetworkDismantler
    from network_dismantling.operators import NodeRemovalOperator

    model = node_selectors.MinSum(
        time_horizon=5, max_iterations=10, tree_break_size=2, reinsertion_size=2
    )
    old = node_selectors.MinSum(
        T=5, max_iter=10, tree_break_threshold_C=2, rg_target_C=2
    )
    graph = nx.cycle_graph(10)
    order = model.dismantling_set(graph)
    assert order and order == model.select(graph) == old.select(graph, 0)
    assert order == model.select(G=graph, num_nodes=0)
    assert model.select(graph, budget=0) == []
    assert model.select(graph, budget=2) == old.select(graph, num_nodes=2)
    assert old.T == model.time_horizon and old.C1 == old.C2 == 2
    assert NetworkDismantler(model, NodeRemovalOperator()).dismantle(graph, 0)[1] == []
    with pytest.raises(TypeError):
        node_selectors.MinSum(T=5, time_horizon=5)


def test_explosive_immunization_iterations():
    cls = node_selectors.ExplosiveImmunization
    assert (
        cls(num_iterations=3).max_iterations
        == cls(max_iterations=3).num_iterations
        == 3
    )
    with pytest.raises(TypeError):
        cls(num_iterations=3, max_iterations=3)


def test_lgd_na_module_and_evaluator_labels():
    from network_dismantling import NetworkDismantler
    from network_dismantling.evaluators import AbsoluteValueStrategy, DismantlingEvaluator
    from network_dismantling.node_selectors.lgd_na import LGD_NA
    from network_dismantling.node_selectors.lgdna import LGDNA
    from network_dismantling.operators import NodeRemovalOperator

    assert LGD_NA is LGDNA
    graph = nx.path_graph(["a", "b", "c"])
    assert LGD_NA().select(graph, budget=1) == LGDNA().select(graph, num_nodes=1)
    models = [NetworkDismantler(cls(), NodeRemovalOperator()) for cls in (LGD_NA, LGDNA)]
    ev = DismantlingEvaluator([], AbsoluteValueStrategy())
    results = ev.compare_strategies(graph, models, budget=1, evaluator=ev)
    assert list(results) == ["NetworkDismantler/LGDNA", "NetworkDismantler/LGDNA #2"]

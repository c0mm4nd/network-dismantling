import subprocess
import sys
from importlib import import_module

import networkx as nx
import pytest

from network_dismantling import NetworkDismantler, registry
from network_dismantling.node_selectors import Degree, NodeSelector
from network_dismantling.selector import selector_id


def test_lightweight_discovery_and_import():
    # conftest imports torch, so check the real import path in a fresh process.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from network_dismantling import registry
from network_dismantling.node_selectors import Degree
assert len(registry.list()) == 57
assert registry.describe("MIND").dependencies == ("ml",)
assert registry.create("Degree").__class__ is Degree
assert not {"torch", "torch_geometric", "sklearn", "scipy", "numpy"}.intersection(sys.modules)
""",
        ],
        check=True,
    )


def test_builtin_catalog_is_complete_and_loadable():
    names = registry.list()
    assert len(names) == len(set(names)) == 57
    ids = set()
    for name in names:
        info = registry.describe(name)
        cls = registry.resolve(name)
        package = import_module("network_dismantling." + info.module.split(".")[0])
        assert getattr(package, name) is cls
        assert name in package.__all__
        assert info.element == cls.element_kind
        assert registry.resolve(selector_id(cls)) is cls
        ids.add(selector_id(cls))
        for alias in info.aliases:
            assert getattr(package, alias) is cls
            assert registry.describe(alias) is info
            assert alias not in names
    assert len(ids) == 57


def test_filters_and_creation():
    assert registry.list(directed=True) == ["DNE", "DNE_MF", "StrongPairGreedy", "TAD"]
    assert len(registry.list(element="edge")) == 13
    assert "MIND" in registry.list(requires_training=False, supports_checkpoint=True)
    assert "GASC_BA" in registry.list(requires_training=True)
    assert registry.list(objective="protected_path", weighted=True) == [
        "EigenScoreCut",
        "NaiveEdgeCut",
        "PathAttackGreedy",
        "PathAttackLP",
    ]
    assert registry.create("LGDNA", rule="CND").rule == "CND"
    with pytest.raises(KeyError):
        registry.create("network_dismantling.any_module")
    with pytest.raises(ValueError):
        registry.list(element="typo")
    with pytest.raises(TypeError):
        registry.create("Degree", unused=True)


def test_custom_registration_is_process_local_and_cannot_shadow_builtins():
    class First(NodeSelector):
        def select(self, G, budget):
            return list(G)[:budget]

    with pytest.raises(TypeError):
        registry.register(NodeSelector, objective="example")
    for cls in [Degree, type("LGDNA", (First,), {})]:
        with pytest.raises(ValueError):
            registry.register(cls, objective="example")
    registry.register(First, objective="example")
    try:
        assert registry.list(objective="example") == ["First"]
        assert len(registry.list(builtins_only=True)) == 57
        graph = nx.path_graph(["x", "y"])
        assert NetworkDismantler(registry.create("First")).dismantle(graph, 1)[1] == [
            "x"
        ]
    finally:
        registry.unregister("First")
    with pytest.raises(KeyError):
        registry.unregister("Degree")

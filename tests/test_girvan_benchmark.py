from pathlib import Path

from benchmarks.girvan_refined import refine_partition
import networkx as nx
import pytest

from benchmarks import girvan, girvan_refined
from benchmarks.check import read
from benchmarks.quality import meets
from network_dismantling.edge_selectors import GirvanNewman

ROOT = Path(__file__).parents[1] / "benchmarks/results"


@pytest.mark.parametrize("z", girvan.POINTS)
def test_planted_degrees(z):
    g = girvan.graph(z, 7)
    assert set(dict(g.degree).values()) == {16}
    for group in range(4):
        outward = [
            sum(u // 32 != group for u in g[v])
            for v in range(32 * group, 32 * group + 32)
        ]
        assert sum(outward) == z * 32
        assert max(outward) - min(outward) <= 1


def test_assignment_and_direction():
    assert girvan.correct("".join(c * 32 for c in "3102")) == 128
    assert girvan.correct("0123" * 32) == 32
    with pytest.raises(ValueError):
        girvan.correct("1" * 128)
    assert meets("GirvanNewman-accuracy", 0.305, 0.325)
    assert not meets("GirvanNewman-accuracy", 0.304, 0.325)


def test_refinement_uses_topology_and_preserves_group_count():
    g = nx.barbell_graph(5, 0)
    parts = [set(range(4)), set(range(4, 10))]
    refined = refine_partition(g, parts)
    assert parts[0] == set(range(4))
    assert refined == [set(range(5)), set(range(5, 10))]
    assert nx.community.modularity(g, refined) > nx.community.modularity(g, parts)
    with pytest.raises(ValueError):
        refine_partition(g, [{1}, set(g)])


def test_optional_backend():
    with pytest.raises(ValueError):
        GirvanNewman(backend="unknown")
    pytest.importorskip("igraph")
    g = nx.relabel_nodes(nx.path_graph(6), {1: "x"})
    assert GirvanNewman(backend="igraph").select(g, 3) == GirvanNewman().select(g, 3)
    assert g.size() == 5


def test_replay_four_way_split():
    ig = pytest.importorskip("igraph")
    if ig.__version__ != "0.11.9":
        pytest.skip("Frozen tie handling uses igraph 0.11.9")
    row = read(ROOT / "girvan.csv", ["zout", "seed"])["7.5", "0"]
    assert girvan.run((7.5, 0))[2:] == (
        int(row["cuts"]),
        int(row["correct"]),
        row["labels"],
    )
    refined = read(ROOT / "girvan_refined.csv", ["zout", "seed"])["7.5", "0"]
    assert girvan_refined.refine(7.5, 0, row["labels"]) == refined["labels"]


@pytest.mark.parametrize("backend", ["igraph", "networkx"])
@pytest.mark.parametrize(
    "graph", [nx.cycle_graph(6), nx.house_graph(), nx.barbell_graph(3, 1)]
)
def test_recomputed_edge_scores_by_path_enumeration(backend, graph):
    """Check each cut against the fractions of geodesics crossing each edge."""
    from fractions import Fraction
    from itertools import combinations, pairwise

    if backend == "igraph":
        pytest.importorskip("igraph")
    residual = graph.copy()
    for edge in GirvanNewman(backend=backend).iter_cuts(graph):
        scores = {frozenset(e): Fraction(0) for e in residual.edges}
        for component in nx.connected_components(residual):
            for u, v in combinations(component, 2):
                paths = list(nx.all_shortest_paths(residual, u, v))
                for path in paths:
                    for link in pairwise(path):
                        scores[frozenset(link)] += Fraction(1, len(paths))
        assert scores[frozenset(edge)] == max(scores.values())
        residual.remove_edge(*edge)
    assert residual.size() == 0

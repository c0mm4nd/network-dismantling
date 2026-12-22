import networkx as nx
import pytest

from network_dismantling.edge_selectors import TileDamage


def test_crossings_and_whole_tile_budget():
    graph = nx.Graph([(0, 1), (2, 3), (4, 5)])
    pos = [(0, 0.5), (1, 0.5), (0.5, 0), (0.5, 1), (0.8, 0.9), (1, 1)]
    nx.set_node_attributes(graph, dict(enumerate(pos)), "pos")
    selector = TileDamage(3)
    assert selector.select_tiles(graph, 1) == [(0, 1), (2, 3)]
    assert selector.select(graph, 1) == [(0, 1)]
    assert selector.select_tiles(graph, 3) == list(graph.edges)
    assert graph.number_of_edges() == 3


def test_diagonal_and_invalid_coordinates():
    method = TileDamage(2)
    assert method._tiles((1, 1, 0), (0, 0, 1)) == {(1, 1, 0), (0, 0, 1)}
    with pytest.raises(ValueError, match="pos"):
        method.select(nx.path_graph(2), 1)
    assert method.select(nx.Graph(), 2) == []


def test_author_order_all_public_tile_budgets():
    from pathlib import Path
    from benchmarks.check import read
    from benchmarks.tiles import cases

    results = Path(__file__).parents[1] / "benchmarks/results"
    orders = read(results / "tile_orders.csv", ["graph", "step"])
    for name, g, _ in cases():
        edges = list(g.edges)
        expected = []
        step = 0
        while len(expected) < g.size():
            step += 1
            row = orders[name, str(step)]
            expected.extend(edges[int(i)] for i in row["edges"].split())
            assert TileDamage(5).select_tiles(g, step) == expected
        assert len(set(expected)) == g.size()
        assert TileDamage(5).select(g, g.size()) == expected

from pathlib import Path
import os

import networkx as nx
import numpy as np
import pytest

from benchmarks import sndhc
from benchmarks.check import read
from network_dismantling.spatial import GA_SNDHC


def test_cost_constrained_regions_and_repeatability():
    g = nx.path_graph(["a", "b", "c", "d"])
    for i, v in enumerate(g):
        g.nodes[v]["pos"] = (0.25 + 0.5 * (i // 2), 0.25 + 0.5 * (i % 2))
    model = GA_SNDHC(
        grid_size=2, radius=0.1, num_generations=3, cost_constraint_alpha=0.5
    )
    cells, cuts = model.optimize_regions(g, seed=4)
    assert cells and cuts == [list(g)[i] for i in cells]
    assert sum(g.degree[v] for v in cuts) <= 3
    assert (cells, cuts) == model.optimize_regions(g, seed=4)
    model.cost_constraint_alpha = 0
    assert model.optimize_regions(g, seed=4) == ([], [])
    model.cost_constraint_alpha = 1
    assert model.optimize_regions(g, seed=4) == (list(range(4)), list(g))
    assert model.optimize_regions(nx.Graph()) == ([], [])
    with pytest.raises(ValueError):
        model.optimize_regions(g, draws=0)


def test_minnesota_cost_region_geometry_and_lcc():
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE for Minnesota")
    rows = read(Path(sndhc.__file__).parent / "results/sndhc.csv", ["seed"])
    g = sndhc.graph(Path(cache))
    points = np.array([g.nodes[v]["pos"] for v in g])
    total = sum(g.degree[v] ** 2 for v in g)
    assert total == 17998
    for (seed,), row in rows.items():
        cuts = set()
        cost = 0
        for i in map(int, row["cells"].split()):
            center = (np.array(divmod(i, 100)) + 0.5) / 100
            inside = np.flatnonzero(np.linalg.norm(points - center, axis=1) <= 0.005)
            assert len(inside) > 0
            cost += sum(g.degree[v] ** 2 for v in inside)
            cuts.update(inside)
        assert cost == int(row["cost"]) <= 0.2 * total
        assert cuts == set(map(int, row["cuts"].split()))
        h = g.copy()
        h.remove_nodes_from(cuts)
        assert max(map(len, nx.connected_components(h))) == int(row["largest"])
        if seed == "0":
            assert sndhc.run(g, 0)[1:] == (
                cost,
                2640,
                int(row["largest"]),
                row["cells"],
                row["cuts"],
            )

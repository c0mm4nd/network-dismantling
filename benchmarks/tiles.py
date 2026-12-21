"""Replay Blagojević et al.'s C++ segment traversal on seeded 2D and 3D layouts."""

import random
import networkx as nx
from network_dismantling.edge_selectors import TileDamage


def cases():
    for dim in (2, 3):
        for seed in range(3):
            g = nx.gnm_random_graph(100, 250, seed=seed)
            rng = random.Random(seed)
            points = [[rng.random() for _ in range(dim)] for v in g]
            nx.set_node_attributes(g, dict(enumerate(points)), "pos")
            yield f"ER-{dim}D-{seed}", g, points


if __name__ == "__main__":
    import PhysNetRobCPP as ref

    print("graph,edge,tiles")
    for name, g, points in cases():
        fn = (
            ref.get_intersecting_tiles
            if len(points[0]) == 2
            else ref.get_intersecting_tiles_3D
        )
        for i, cells in enumerate(fn(points, list(g.edges), 5)):
            print(name, i, " ".join(".".join(map(str, c)) for c in cells), sep=",")


def comparisons(root, read, expect):
    rows = read(root / "tiles.csv", ["graph", "edge"])
    expect(rows, ((name, str(i)) for name, g, _ in cases() for i in range(g.size())))
    for name, g, points in cases():
        model = TileDamage(5)
        tiles = {}
        for i, (u, v) in enumerate(g.edges):
            cells = {
                tuple(map(int, c.split(".")))
                for c in rows[name, str(i)]["tiles"].split()
            }
            if not cells or cells != model._tiles(points[u], points[v]):
                raise ValueError(
                    f"Segment traversal differs from authors on {name} edge {i}"
                )
            for cell in cells:
                tiles.setdefault(cell, set()).add((u, v))
        cuts = set(model.select_tiles(g, 1))
        if cuts not in tiles.values():
            raise ValueError("Infeasible tile")
        yield name, "TileDamage-cost", g.size() - len(cuts), g.size() - max(
            map(len, tiles.values())
        )

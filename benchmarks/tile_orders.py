"""Run the PhysNetRobustness C++ greedy tile order through the final edge."""

import networkx as nx

from .tiles import TileDamage, cases


def author_orders(ref):
    for name, g, points in cases():
        traverse = (
            ref.get_intersecting_tiles
            if len(points[0]) == 2
            else ref.get_intersecting_tiles_3D
        )
        paths = traverse(points, list(g.edges), 5)
        # The C++ kernel resolves ties by lowest integer id. Share the
        # public selector's lexicographic order, independently of traversal.
        cells = sorted({tuple(c) for path in paths for c in path})
        ids = {cell: i for i, cell in enumerate(cells)}
        mapped = [[ids[tuple(c)] for c in path] for path in paths]
        order, through, ends = ref.get_attack_order(len(ids), mapped)
        remaining = set(range(len(paths)))
        for step, (cell, t, e) in enumerate(zip(order, through, ends, strict=True), 1):
            batch = {i for i in remaining if cell in mapped[i]}
            if not batch or len(batch) != t + e:
                raise ValueError("Invalid C++ batch")
            remaining.difference_update(batch)
            yield name, step, ".".join(map(str, cells[cell])), t, e, " ".join(
                map(str, sorted(batch))
            )
        if remaining:
            raise ValueError("Incomplete C++ order")


if __name__ == "__main__":
    import PhysNetRobCPP as ref

    print("graph,step,tile,through,endpoints,edges")
    for row in author_orders(ref):
        print(*row, sep=",")


def comparisons(root, read, expect):
    orders = read(root / "tile_orders.csv", ["graph", "step"])
    traversal = read(root / "tiles.csv", ["graph", "edge"])
    keys = []
    for name, g, _ in cases():
        edges = list(g.edges)
        model = TileDamage(5)
        author, local = g.copy(), g.copy()
        total = target = 0
        order = []
        for step, cuts in enumerate(model._batches(g), 1):
            key = name, str(step)
            keys.append(key)
            row = orders.get(key)
            if not row:
                raise ValueError("Expected one result per tile removal step")
            ids = list(map(int, row["edges"].split()))
            if (
                not ids
                or ids != sorted(set(ids))
                or ids[0] < 0
                or ids[-1] >= len(edges)
            ):
                raise ValueError("Invalid tile edge ids")
            paths = [traversal[name, str(i)]["tiles"].split() for i in ids]
            tile = row["tile"]
            endpoints = sum(tile in (p[0], p[-1]) for p in paths)
            expected = [edges[i] for i in ids]
            if (
                endpoints != int(row["endpoints"])
                or len(ids) - endpoints != int(row["through"])
                or any(tile not in p for p in paths)
                or any(not author.has_edge(*e) for e in expected)
                or cuts != expected
            ):
                raise ValueError("Invalid tile batch or different order from authors")
            order.extend(expected)
            author.remove_edges_from(expected)
            local.remove_edges_from(cuts)
            target += len(max(nx.connected_components(author), key=len))
            total += len(max(nx.connected_components(local), key=len))
        if author.size() or local.size() or model.select_tiles(g, step) != order:
            raise ValueError("Incomplete tile removal order")
        yield name, "TileDamage-curve-cost", total, target
    expect(orders, keys)

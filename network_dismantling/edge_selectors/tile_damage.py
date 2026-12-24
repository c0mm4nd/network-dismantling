"""Grid intersection model of Blagojević et al., Communications Physics (2025)."""

from collections import defaultdict
from collections.abc import Hashable, Iterator
from math import floor

import networkx as nx

from .._api import renamed_keywords, selection, validate_budget
from ..utils.common import require_simple_undirected
from .edge_selector import EdgeSelector


class TileDamage(EdgeSelector):
    """Greedy tile removal for straight edges with 2D or 3D unit-box coordinates."""

    def __init__(self, divisions: int = 10):
        if not isinstance(divisions, int) or divisions < 1:
            raise ValueError("divisions must be a positive integer")
        self.divisions = divisions

    def _tiles(self, start, end):
        # Partition the segment at grid planes. Ignore isolated interior
        # corner contacts and include the tiles that own the endpoints.
        side = self.divisions

        def tile(point):
            return tuple(min(side - 1, floor(x * side)) for x in point)

        cuts = {0.0, 1.0}
        for x, y in zip(start, end):
            if x != y:
                for i in range(
                    floor(min(x, y) * side) + 1, floor(max(x, y) * side) + 1
                ):
                    t = (i / side - x) / (y - x)
                    if 0 < t < 1:
                        cuts.add(t)
        result = {tile(start), tile(end)}
        ordered = sorted(cuts)
        for a, b in zip(ordered, ordered[1:]):
            t = (a + b) / 2
            result.add(tile(x + t * (y - x) for x, y in zip(start, end)))
        return result

    def _batches(self, G: nx.Graph) -> Iterator[list[tuple[Hashable, Hashable]]]:
        require_simple_undirected(G)
        points = {
            v: tuple(map(float, data.get("pos", ()))) for v, data in G.nodes(data=True)
        }
        if G and (
            {len(p) for p in points.values()} not in ({2}, {3})
            or any(not 0 <= x <= 1 for p in points.values() for x in p)
        ):
            raise ValueError("Expected consistent 2D or 3D pos values in [0, 1]")
        edges = list(G.edges)
        cells = [self._tiles(points[u], points[v]) for u, v in edges]
        hits = defaultdict(set)
        for index, tiles in enumerate(cells):
            for tile in tiles:
                hits[tile].add(index)
        while hits:
            tile = min(hits, key=lambda t: (-len(hits[t]), t))
            batch = sorted(hits[tile])
            yield [edges[i] for i in batch]
            for i in batch:
                for t in cells[i]:
                    hits[t].remove(i)
                    if not hits[t]:
                        del hits[t]

    @renamed_keywords(num_tiles="budget")
    def select_tiles(self, G: nx.Graph, budget: int) -> list[tuple[Hashable, Hashable]]:
        """Return all affected edges under a whole-tile budget."""
        from itertools import islice

        budget = validate_budget(budget)
        return [
            edge
            for batch in islice(self._batches(G), min(budget, G.number_of_edges()))
            for edge in batch
        ]

    @selection("num_edges", edges=True)
    def select(self, G: nx.Graph, budget: int) -> list[tuple[Hashable, Hashable]]:
        """Return up to budget edge pairs in removal order.

        Cut edges in greedy tile order using unit-box positions. A budget can split a
        tile.
        """
        from itertools import chain, islice

        return list(
            islice(
                chain.from_iterable(self._batches(G)), min(budget, G.number_of_edges())
            )
        )

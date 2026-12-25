"""Measure connectivity along one observed removal order."""

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from math import comb
from typing import Any, Literal

import networkx as nx


@dataclass(frozen=True)
class RemovalCurve:
    """One entry per prefix, starting with the untouched graph.

    Sizes count vertices. Pairs count unordered vertex pairs in the same
    component. Both series include isolates in the graph at each step.
    """

    element: Literal["node", "edge"]
    connectivity: Literal["connected", "strong", "weak"]
    original_nodes: int
    original_edges: int
    sizes: tuple[int, ...]
    pairs: tuple[int, ...]

    @property
    def capacity(self) -> int:
        """Number of elements in a complete order."""
        return self.original_nodes if self.element == "node" else self.original_edges

    @property
    def lcc_ratio(self) -> tuple[float, ...]:
        """Largest component sizes relative to the original vertex count."""
        return tuple(s / (self.original_nodes or 1) for s in self.sizes)

    def target_count(
        self, target_fraction: float, *, strict: bool = False
    ) -> int | None:
        """First prefix with ratio <= target_fraction (or < if strict).

        Return None if the observed order never reaches the target.
        """
        if not 0 <= target_fraction <= 1:
            raise ValueError("target_fraction must be in [0, 1]")
        for i, ratio in enumerate(self.lcc_ratio):
            if ratio < target_fraction or (not strict and ratio == target_fraction):
                return i
        return None

    def auc(self, *, rule: Literal["right", "left", "trapezoid"] = "right") -> float:
        """Area under the size ratio versus fraction removed, through the last cut."""
        total: float = sum(self.sizes[1:])
        delta = self.sizes[0] - self.sizes[-1]
        if rule == "left":
            total += delta
        elif rule == "trapezoid":
            total += delta / 2
        elif rule != "right":
            raise ValueError("Expected right, left or trapezoid")
        return total / (self.capacity * self.original_nodes or 1)

    def aoc(self, *, rule: Literal["right", "left", "trapezoid"] = "right") -> float:
        """Area above the curve up to the observed removal fraction."""
        return (len(self.sizes) - 1) / (self.capacity or 1) - self.auc(rule=rule)

    def schneider_r(self) -> float:
        """Mean post-removal LCC fraction for a complete undirected node order."""
        self._require_full("node")
        return self.auc()

    def anc(self) -> float:
        """Mean remaining pair fraction after each edge cut, normalized by initial pairs."""
        self._require_full("edge")
        return sum(self.pairs[1:]) / (self.pairs[0] * self.capacity or 1)

    def _require_full(self, element: str) -> None:
        if (
            self.connectivity != "connected"
            or self.element != element
            or len(self.sizes) != self.capacity + 1
        ):
            raise ValueError(f"Expected a complete undirected {element} order")


def _undirected(
    G: nx.Graph, order: list[Any], element: str, removed: set[Hashable]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    # Restore elements in reverse, tracking each newly connected pair once.
    active = set(G)
    if element == "node":
        active.difference_update(removed)
    parts = nx.utils.UnionFind(active)
    largest = int(bool(active))
    pairs = 0

    def merge(u: Hashable, v: Hashable) -> None:
        nonlocal largest, pairs
        a, b = parts[u], parts[v]
        if a != b:
            pairs += parts.weights[a] * parts.weights[b]
            parts.union(a, b)
            largest = max(largest, parts.weights[parts[a]])

    for u, v in G.edges:
        if element == "node":
            if u in active and v in active:
                merge(u, v)
        elif frozenset((u, v)) not in removed:
            merge(u, v)

    sizes, counts = [largest], [pairs]
    for item in reversed(order):
        if element == "edge":
            merge(*item)
        else:
            active.add(item)
            largest = max(largest, 1)
            for v in G[item]:
                if v in active:
                    merge(item, v)
        sizes.append(largest)
        counts.append(pairs)
    return tuple(reversed(sizes)), tuple(reversed(counts))


def _directed(
    G: nx.DiGraph, order: list[Any], element: str, connectivity: str
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    components = (
        nx.strongly_connected_components
        if connectivity == "strong"
        else nx.weakly_connected_components
    )
    graph = G.copy()
    sizes, counts = [], []
    for i in range(len(order) + 1):
        if i:
            if element == "node":
                graph.remove_node(order[i - 1])
            else:
                graph.remove_edge(*order[i - 1])
        groups = [len(c) for c in components(graph)]
        sizes.append(max(groups, default=0))
        counts.append(sum(comb(s, 2) for s in groups))
    return tuple(sizes), tuple(counts)


def removal_curve(
    G: nx.Graph,
    removed: Iterable[Any],
    *,
    element: Literal["node", "edge"] = "node",
    connectivity: Literal["connected", "strong", "weak"] | None = None,
) -> RemovalCurve:
    """Evaluate one partial or complete order without running a selector.

    Use reverse union-find for undirected graphs. On directed graphs recompute
    strong (default) or weak components after each cut, preserving orientation.
    Each element costs one unit. Parallel edges require keyed cuts and are
    unsupported.
    """
    if G.is_multigraph():
        raise nx.NetworkXNotImplemented("Removal curves require a simple graph")
    if element not in ("node", "edge"):
        raise ValueError("Expected node or edge")
    if connectivity is None:
        connectivity = "strong" if G.is_directed() else "connected"
    order = list(removed)
    seen: set[Hashable] = set()
    for item in order:
        if element == "node":
            if item not in G:
                raise ValueError(f"Unknown node {item!r}")
            key = item
        else:
            if (
                not isinstance(item, (list, tuple))
                or len(item) != 2
                or not G.has_edge(*item)
            ):
                raise ValueError(f"Expected an existing edge pair, got {item!r}")
            key = tuple(item) if G.is_directed() else frozenset(item)
        if key in seen:
            raise ValueError(f"Repeated {element} {item!r}")
        seen.add(key)
    if G.is_directed():
        if connectivity not in ("strong", "weak"):
            raise ValueError("Use strong or weak connectivity for directed graphs")
        sizes, pairs = _directed(G, order, element, connectivity)
    else:
        if connectivity != "connected":
            raise ValueError("Use connected for undirected graphs")
        sizes, pairs = _undirected(G, order, element, seen)
    return RemovalCurve(
        element, connectivity, len(G), G.number_of_edges(), sizes, pairs
    )

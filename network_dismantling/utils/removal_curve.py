"""Evaluate static removal sequences by adding vertices in reverse order."""

import networkx as nx

from .._api import renamed_keywords


@renamed_keywords(fraction="target_fraction")
def target_count(graph: nx.Graph, order: list, target_fraction: float = 0.01) -> int:
    """First removal count at which all components have size <= target_fraction * N.

    Includes the removal reaching the target. The order must cover the graph.
    """
    if not 0 <= target_fraction <= 1 or len(order) != len(graph) or set(order) != set(graph):
        raise ValueError("Expected a full permutation and a fraction in [0, 1]")
    parts = nx.utils.UnionFind()
    active = set()
    limit = target_fraction * len(graph)
    for i in range(len(order) - 1, -1, -1):
        v = order[i]
        parts.union(v, *(w for w in graph[v] if w in active))
        if parts.weights[parts[v]] > limit:
            return i + 1
        active.add(v)
    return 0


@renamed_keywords(fraction="target_fraction")
def reinsert(
    graph: nx.Graph, order: list, target_fraction: float = 0.01, *, graph_order: bool = False
) -> list:
    """Return an inclusion-minimal target set by greedy reverse reinsertion.

    Limit component sizes to at most target_fraction times the original node count.
    Restore the cheapest merges first. Ties use reverse ranking order by
    default or the graph's node order when graph_order is enabled.
    This is optional postprocessing and is evaluated separately from raw scores.
    """
    k = target_count(graph, order, target_fraction)
    selected = order[:k]
    present = set(order[k:])
    remaining = dict.fromkeys(
        (v for v in graph if v not in present) if graph_order else reversed(selected)
    )
    parts = nx.utils.UnionFind(present)
    for u, v in graph.edges:
        if u in present and v in present:
            parts.union(u, v)
    limit = target_fraction * len(graph)
    while remaining:
        best = None
        size = limit
        blocked = []
        for v in remaining:
            groups = {parts[u] for u in graph[v] if u in present}
            cost = 1 + sum(parts.weights[group] for group in groups)
            if cost > limit:
                blocked.append(v)
            elif best is None or cost < size:
                best = v
                size = cost
        # A merge already exceeding the limit cannot become cheaper.
        for v in blocked:
            del remaining[v]
        if best is None:
            break
        del remaining[best]
        parts.union(best, *(u for u in graph[best] if u in present))
        present.add(best)
    return [v for v in selected if v not in present]


def refine_prefixes(graph, order, window, threshold=0.0):
    """One backward sweep of adjacent swaps within fixed policy windows.

    Only the prefix ending between the exchanged vertices can change.
    Reverse insertion scores both possibilities before committing one.
    Return the order through the first LCC strictly below the absolute
    threshold. An incomplete order leaves all unranked vertices in place.
    """
    if window < 1 or not isinstance(window, int):
        raise ValueError("Expected a positive integer window")
    if graph.is_directed():
        raise nx.NetworkXNotImplemented("Expected an undirected graph")
    ranked = list(order)
    cuts = set(ranked)
    if len(cuts) != len(ranked) or not cuts.issubset(graph):
        raise ValueError("Expected distinct graph vertices")

    active = set(graph) - cuts
    parts = nx.utils.UnionFind(active)
    for u in active:
        for v in graph[u]:
            if v in active:
                parts.union(u, v)
    largest = max((parts.weights[parts[u]] for u in active), default=0)

    def fragments(v):
        roots = {parts[u] for u in graph[v] if u in active}
        size = max(largest, 1 + sum(parts.weights[r] for r in roots))
        return size, roots

    stop = len(ranked)
    for i in reversed(range(len(ranked))):
        size, roots = fragments(ranked[i])
        if i % window and size > largest:
            other, neighbors = fragments(ranked[i - 1])
            if other < size:
                ranked[i - 1], ranked[i] = ranked[i], ranked[i - 1]
                size, roots = other, neighbors
        parts.union(ranked[i], *roots)
        active.add(ranked[i])
        largest = size
        if largest < threshold:
            stop = i
    return ranked[:stop]

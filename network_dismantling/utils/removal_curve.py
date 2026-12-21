"""Evaluate static removal sequences by adding vertices in reverse order."""

import networkx as nx


def target_count(graph: nx.Graph, order: list, fraction: float = 0.01) -> int:
    """First removal count at which all components have size <= fraction * N.

    Includes the removal reaching the target. The order must cover the graph.
    """
    if not 0 <= fraction <= 1 or len(order) != len(graph) or set(order) != set(graph):
        raise ValueError("Expected a full permutation and a fraction in [0, 1]")
    parts = nx.utils.UnionFind()
    active = set()
    limit = fraction * len(graph)
    for i in range(len(order) - 1, -1, -1):
        v = order[i]
        parts.union(v, *(w for w in graph[v] if w in active))
        if parts.weights[parts[v]] > limit:
            return i + 1
        active.add(v)
    return 0

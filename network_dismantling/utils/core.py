"""Local degree updates for greedy k-core minimization."""

from collections import Counter


def lost_vertices(adj, vertex, k):
    """Peel a single cascade on a k-core without mutating the adjacency."""
    removed = {vertex}
    pending = [vertex]
    losses = Counter()
    while pending:
        for u in adj[pending.pop()]:
            if u not in removed:
                losses[u] += 1
                if len(adj[u]) - losses[u] < k:
                    removed.add(u)
                    pending.append(u)
    return removed

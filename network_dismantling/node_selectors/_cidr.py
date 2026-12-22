"""Incremental collective influence and batched disjoint-set reinsertion."""

from heapq import heapify, heappop, heappush


def _within_limit(adj, removed, limit):
    visited = set(removed)
    for v in range(len(adj)):
        if v in visited:
            continue
        start = len(visited)
        pending = [v]
        visited.add(v)
        while pending:
            if len(visited) - start > limit:
                return False
            for u in adj[pending.pop()]:
                if u not in visited:
                    visited.add(u)
                    pending.append(u)
    return True


def _candidates(adj, radius):
    n = len(adj)
    period = max(1, n // 100)

    def score(v):
        degree = len(adj[v])
        if radius == 0:
            return degree
        if degree <= 1:
            return 0
        shell = adj[v]
        if radius > 1:
            visited = {v}
            for _ in range(1, radius):
                visited.update(shell)
                shell = set().union(*(adj[u] for u in shell)) - visited
        return (degree - 1) * sum(len(adj[u]) - 1 for u in shell)

    scores = [score(v) for v in range(n)]
    heap = [(-s, v) for v, s in enumerate(scores)]
    heapify(heap)
    removed = []
    while heap:
        value, v = heappop(heap)
        if scores[v] != -value:
            continue
        scores[v] = -1
        removed.append(v)
        for u in adj[v]:
            adj[u].remove(v)
        if len(removed) % period == 0 and _within_limit(adj, removed, n // 100):
            break
        # Only shells within radius+1 of the removed vertex can change.
        affected = set(adj[v])
        frontier = affected
        for _ in range(radius):
            frontier = set().union(*(adj[u] for u in frontier)) - affected
            affected.update(frontier)
        for u in affected:
            new = score(u)
            if scores[u] != new:
                scores[u] = new
                heappush(heap, (-new, u))
    for v in reversed(removed):
        for u in adj[v]:
            adj[u].add(v)
    return removed


def _reinsert(adj, removed):
    import numpy as np

    if not removed:
        return []
    n = len(adj)
    active = bytearray([1]) * n
    for v in removed:
        active[v] = 0
    # Index n pads the rows of the component matrix. It always has size zero.
    parent = np.arange(n + 1, dtype=np.int64)
    size = np.zeros(n + 1, dtype=np.int64)
    size[:n] = np.frombuffer(active, dtype=np.uint8)

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    def join(v, u):
        a, b = find(v), find(u)
        if a != b:
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]

    for v in range(n):
        if active[v]:
            for u in adj[v]:
                if u < v and active[u]:
                    join(v, u)

    # Group the pool by original CI order. Each slot tracks a neighbor's
    # component, including inactive vertices of size zero. Only the current
    # roots are needed because components never split during reinsertion.
    batch = max(1, len(removed) // 1000)
    pending = np.array(removed)
    width = max(len(adj[v]) for v in removed)
    # Avoid a quadratic padded matrix when a sparse graph has a hub.
    width = min(width, 8 + 4 * (sum(map(len, adj)) // n))
    sparse = np.array([len(adj[v]) > width for v in removed])
    roots = np.full((len(removed), width), n, dtype=np.int64)
    for i, v in enumerate(removed):
        if not sparse[i]:
            roots[i, : len(adj[v])] = list(adj[v])
    restored = []
    while len(pending):
        while True:
            merged = parent[roots]
            if np.array_equal(merged, roots):
                break
            roots = merged
        roots.sort(axis=1)
        weights = size[roots]
        weights[:, 1:] *= roots[:, 1:] != roots[:, :-1]
        costs = weights.sum(axis=1)
        for i in np.flatnonzero(sparse):
            neighbors = {find(u) for u in adj[pending[i]] if active[u]}
            costs[i] = sum(size[r] for r in neighbors)
        # Include the earliest tied candidates at the batch boundary.
        take = min(batch, len(pending))
        cutoff = np.partition(costs, take - 1)[take - 1]
        low = np.flatnonzero(costs < cutoff)
        tie = np.flatnonzero(costs == cutoff)[: take - len(low)]
        chosen = np.concatenate((low[np.argsort(costs[low], kind="stable")], tie))
        for i in chosen:
            v = int(pending[i])
            restored.append(v)
            active[v] = 1
            size[v] = 1
            for u in adj[v]:
                if active[u]:
                    join(v, u)
        keep = np.ones(len(pending), dtype=bool)
        keep[chosen] = False
        pending = pending[keep]
        roots = roots[keep]
        sparse = sparse[keep]
    return restored[::-1]

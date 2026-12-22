"""Tree breaking used after decycling by CoreHD and CoreGDM."""

import networkx as nx


def split_forest(graph, budget, limit=0):
    """Cut the centroid of the largest remaining tree, updating the working copy."""
    removed = []
    while graph and len(removed) < budget:
        largest = max(nx.connected_components(graph), key=len)
        if len(largest) <= limit:
            break
        root = next(v for v in graph if v in largest)
        if len(largest) == 1:
            removed.extend(list(graph)[: budget - len(removed)])
            graph.remove_nodes_from(removed)
            break
        # Every vertex has one parent side and zero or more child subtrees.
        parent = {root: None}
        for a, b in nx.bfs_edges(graph, root):
            parent[b] = a
        size = dict.fromkeys(parent, 1)
        worst = dict.fromkeys(parent, 0)
        for v in reversed(parent):
            p = parent[v]
            worst[v] = max(worst[v], len(largest) - size[v])
            if p is not None:
                size[p] += size[v]
                worst[p] = max(worst[p], size[v])
        cut = min(parent, key=worst.get)
        removed.append(cut)
        graph.remove_node(cut)
    return removed


def split_rooted_forest(graph, budget):
    """CoreGDM tree stage. Preserve the root of each pending subtree.

    Equal-size trees use the original position of their root. For a tree
    with two centroids, choose the one closer to that root. After a split,
    the former neighbors of the centroid become the new roots.
    """
    from heapq import heapify, heappop, heappush

    labels = list(graph)
    index = {v: i for i, v in enumerate(labels)}
    queue = [
        (-len(c), min(index[v] for v in c)) for c in nx.connected_components(graph)
    ]
    heapify(queue)
    order = []
    while queue and len(order) < budget:
        negative, i = heappop(queue)
        root = labels[i]
        parent = {root: None}
        for v, w in nx.bfs_edges(graph, root):
            parent[w] = v
        sizes = dict.fromkeys(parent, 1)
        for v in reversed(parent):
            if v != root:
                sizes[parent[v]] += sizes[v]
        # Follow the unique child with more than half of the vertices.
        centroid = root
        for v in parent:
            if sizes[v] * 2 > -negative:
                centroid = v
        for u in graph[centroid]:
            count = (-negative - sizes[centroid]) if u == parent[centroid] else sizes[u]
            heappush(queue, (-count, index[u]))
        order.append(centroid)
        graph.remove_node(centroid)
    return order

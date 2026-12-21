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

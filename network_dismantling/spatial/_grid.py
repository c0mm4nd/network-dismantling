"""Wang et al., Eqs. 11–12. Recalculated scores on a grid of intersections."""

import numpy as np


def _hits(a, b, n, radius):
    # Restrict point-to-segment distances to the segment's padded bounding box.
    lo = np.maximum(0, np.floor((np.minimum(a, b) - radius) * n).astype(int))
    hi = np.minimum(n, np.ceil((np.maximum(a, b) + radius) * n).astype(int))
    x, y = np.ogrid[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1]
    u = x / n - a[0]
    v = y / n - a[1]
    dx, dy = b - a
    length2 = dx * dx + dy * dy
    t = 0 if length2 == 0 else np.clip((u * dx + v * dy) / length2, 0, 1)
    distance2 = (u - t * dx) ** 2 + (v - t * dy) ** 2
    return (x * (n + 1) + y)[distance2 <= radius**2 + 1e-15].astype(np.int32)


def circles(graph, model, edges, seed):
    n = model.grid_size
    r = model.radius
    pos = {
        v: np.asarray(data[model.pos_attr], dtype=float)
        for v, data in graph.nodes(data=True)
    }
    if (
        n < 1
        or not 0 <= r
        or any(p.shape != (2,) or not np.all((0 <= p) & (p <= 1)) for p in pos.values())
    ):
        raise ValueError(
            "Expected a positive grid, nonnegative radius and normalized 2D coordinates"
        )
    rng = np.random.default_rng(seed)
    if edges:
        covers = {(v, w): _hits(pos[v], pos[w], n, r) for v, w in graph.edges}
    else:
        covers = {v: _hits(p, p, n, r) for v, p in pos.items()}
    scores = np.zeros((n + 1) ** 2, dtype=np.int64)
    h = graph.copy()
    for v, indices in covers.items():
        scores[indices] += 1 if edges else h.degree[v]
    result = []
    for _ in range(model.num_circles):
        best = scores.max()
        if not best:
            break
        center = rng.choice(np.flatnonzero(scores == best))
        hits = [v for v, indices in covers.items() if center in indices]
        for v in hits:
            indices = covers.pop(v)
            if edges:
                scores[indices] -= 1
            else:
                scores[indices] -= h.degree[v]
                for w in h[v]:
                    scores[covers[w]] -= 1
                h.remove_node(v)
        result.extend(hits)
    return result

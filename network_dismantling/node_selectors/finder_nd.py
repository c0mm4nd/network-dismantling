"""CPU inference for Fan et al.'s published FINDER_ND online Q-network."""

from collections.abc import Hashable
from pathlib import Path
from hashlib import sha256

import networkx as nx
import numpy as np

from .._api import renamed_keywords, validate_budget
from ..utils.common import require_simple_undirected

REVISION = "dde6f724abca765a2b8eba418cb7f40ccefb4629"
FILENAME = "nrange_30_50_iter_78000.ckpt.data-00000-of-00001"
DIGEST = "20941de834500a82ec6cf478d2e60826322bdb5068ae8e34c70369f3646b4954"

# Online Variable through Variable_6, in numerical order. Byte positions
# from this exact TensorFlow bundle's .index, excluding Adam and target tensors.
TENSORS = [
    (0, 2, 64),
    (1536, 64, 64),
    (174768, 64, 64),
    (223920, 128, 64),
    (322224, 64, 32),
    (346800, 36, 1),
    (347232, 64, 1),
]


def normalize(x):
    x = np.maximum(x, 0)
    return x / np.sqrt(np.maximum((x * x).sum(axis=1, keepdims=True), 1e-12))


class ReleasedPolicy:
    def __init__(self, path):
        blob = Path(path).read_bytes()
        if sha256(blob).hexdigest() != DIGEST:
            raise ValueError("Expected the original FINDER_ND 78000 checkpoint")
        self.weights = [
            np.frombuffer(blob, dtype="<f4", count=m * n, offset=i).reshape(m, n)
            for i, m, n in TENSORS
        ]

    def predict(self, graph, nodes, original_n, original_m):
        w, conv, own, merge, head, out, cross = self.weights
        adj = nx.to_scipy_sparse_array(
            graph, nodelist=nodes, dtype=np.float32, weight=None, format="csr"
        )
        # Last row is the graph embedding, with all active vertices as neighbors.
        h = normalize(np.ones((len(nodes) + 1, 2), dtype=np.float32) @ w)
        for _ in range(3):
            pool = np.vstack((adj @ h[:-1], h[:-1].sum(axis=0)))
            h = normalize(np.hstack((pool @ conv, h @ own)) @ merge)
        hidden = np.maximum((h[:-1] * (h[-1] @ cross)) @ head, 0)
        d = np.diff(adj.indptr)
        aux = np.array(
            [
                1 - len(graph) / original_n,
                1 - graph.size() / original_m,
                (d * (d - 1)).sum() / 2 / original_n**2,
                1,
            ],
            dtype=np.float32,
        )
        return (hidden @ out[:-4] + aux @ out[-4:]).ravel()

    @renamed_keywords(g="G")
    def select(self, G: nx.Graph, budget: int, step: int = 1) -> list[Hashable]:
        """Rank up to budget vertices in batches and fill isolates in graph order."""
        budget = validate_budget(budget)
        if step < 1:
            raise ValueError("step must be positive")
        require_simple_undirected(G)
        h = G.copy()
        labels = list(G)
        order = []
        n, m = len(G), G.size()
        while h.size() and len(order) < budget:
            active = [v for v, d in h.degree if d]
            scores = self.predict(h, active, n, m)
            all_scores = dict(zip(active, scores))
            ranking = np.argsort([-float(all_scores.get(v, -np.inf)) for v in labels])
            for i in ranking[: min(step, budget - len(order), len(active))]:
                if not h.size():
                    break
                order.append(labels[i])
                h.remove_node(labels[i])
        return order + list(h)[: max(0, budget - len(order))]

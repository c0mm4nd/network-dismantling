"""NIRM one-pass inference, Zhang & Wang, CIKM 2022, doi:10.1145/3511808.3557290."""

from collections.abc import Hashable
from pathlib import Path

import networkx as nx
import torch
from torch import Tensor, nn
from torch_geometric.nn import GATConv

from .._api import selection
from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


def _features(graph: nx.Graph) -> Tensor:
    """Five structural inputs in the order used by the released model."""
    means = nx.average_neighbor_degree(graph)
    clustering = nx.clustering(graph, weight=None)
    features = torch.tensor(
        [
            (
                graph.degree[v],
                len(nx.single_source_shortest_path_length(graph, v, cutoff=2)) - 1,
                means[v],
                clustering[v],
                1,
            )
            for v in graph
        ],
        dtype=torch.float32,
    )
    scale = features[:, :3].amax(dim=0)
    features[:, :3] /= torch.where(scale > 0, scale, 1.0)
    return features


class _Ranker(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin1 = nn.Linear(5, 1)
        self.conv1 = GATConv(1, 4, heads=8)
        self.conv2 = GATConv(32, 4, heads=4)
        self.conv3 = GATConv(16, 4, heads=2)
        self.lin2 = nn.Linear(8, 1, bias=False)

    def forward(self, x: Tensor, edges: Tensor) -> Tensor:
        h = self.lin1(x)
        for conv in (self.conv1, self.conv2, self.conv3):
            h = conv(h, edges)
        # Fuse local dot products and global projections via the closed
        # neighborhood mean. This avoids a dense all-pairs similarity matrix.
        src, dst = edges
        pooled = h.index_add(0, dst, h[src])
        pooled /= (1 + torch.bincount(dst, minlength=len(x)))[:, None]
        return x[:, 0] + (h * pooled).sum(dim=1) + self.lin2(pooled).flatten()


def _load(checkpoint: Path | str) -> _Ranker:
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = dict(data.get("model_state_dict", data))
    # The authors' PyG 1.7 checkpoint stores the shared projection twice.
    for layer in ("conv1.", "conv2.", "conv3."):
        if layer + "att_l" in state:
            state[layer + "att_src"] = state.pop(layer + "att_l")
            state[layer + "att_dst"] = state.pop(layer + "att_r")
            projection = state.pop(layer + "lin_l.weight")
            if not torch.equal(projection, state.pop(layer + "lin_r.weight")):
                raise ValueError("Expected a shared NIRM projection")
            state[layer + "lin.weight"] = projection
    with torch.device("meta"):
        model = _Ranker()
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()


class NIRM(NodeSelector):
    """Load the authors' NIRM_onepass.pkl and rank the original graph once.

    See docs/methods.md for the source checkpoint. No automatic downloads.
    """

    def __init__(self, checkpoint: Path | str):
        self.model = _load(checkpoint)

    @torch.inference_mode()
    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Rank vertices in one forward pass with the supplied one-pass checkpoint.
        Requires a simple undirected graph.
        """
        require_simple_undirected(G)
        if not G:
            return []
        ids = {v: i for i, v in enumerate(G)}
        arcs = [(ids[u], ids[v]) for u in G for v in G[u]]
        edges = torch.tensor(arcs, dtype=torch.long).reshape(-1, 2).T
        scores = self.model(_features(G), edges)
        nodes = list(ids)
        return [
            nodes[i]
            for i in scores.argsort(descending=True, stable=True)[:budget].tolist()
        ]

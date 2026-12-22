"""MIND inference, Tian et al., AAAI 2026, doi:10.1609/aaai.v40i31.39790.

Adapted from HaozheTian/MIND-ND (MIT). See weights/MIND-LICENSE.md.
The bundled actor uses six message iterations, four heads and 16 features.
"""

from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch
from torch import Tensor, nn
from torch_geometric.nn import GraphNorm

from ..utils.common import require_simple_undirected
from ..utils.removal_curve import refine_prefixes
from .node_selector import NodeSelector


def _gate() -> nn.Sequential:
    return nn.Sequential(
        nn.LeakyReLU(0.2), nn.Linear(16, 32), nn.LeakyReLU(0.2), nn.Linear(32, 4)
    )


class _MessageLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.W_src = nn.Linear(16, 16)
        self.W_dst = nn.Linear(16, 16)
        self.mlp_a_src = _gate()
        self.mlp_a_dst = _gate()

    def forward(self, x: Tensor, src: Tensor, dst: Tensor) -> Tensor:
        message = self.W_src(x)[src]
        local = self.W_dst(x)
        gates = self.mlp_a_src(message + local[dst]).sigmoid()
        messages = gates.unsqueeze(-1) * message.reshape(-1, 4, 4)
        self_gates = self.mlp_a_dst(local).sigmoid()
        own = self_gates.unsqueeze(-1) * local.reshape(-1, 4, 4)
        aggregate = torch.zeros_like(own).index_add_(0, dst, messages)
        return (own + aggregate).flatten(1)


class _Embedding(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("x_init", torch.ones(1, 16))
        self.convs = nn.ModuleList(_MessageLayer() for _ in range(6))
        self.graph_norm = GraphNorm(96, eps=1e-4)

    def forward(self, size: int, src: Tensor, dst: Tensor) -> Tensor:
        x = self.x_init.expand(size + 1, -1)
        profile = []
        for layer in self.convs:
            raw = layer(x, src, dst)
            profile.append(raw)
            x = raw.relu()
        features = self.graph_norm(torch.cat(profile, dim=1))
        # The last node receives every node's messages but is never an action.
        return torch.cat((features[:-1], features[-1].expand(size, -1)), dim=1)


class _Policy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.graph_embedding = _Embedding()
        self.mlp = nn.Sequential(
            nn.Linear(192, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, graph: nx.Graph) -> Tensor:
        ids = {node: i for i, node in enumerate(graph)}
        n = len(ids)
        edges = [(ids[u], ids[v]) for u, v in graph.edges]
        edges += [(j, i) for i, j in edges]
        edges.extend((i, n) for i in range(n))
        src, dst = torch.tensor(edges, device=self.mlp[0].weight.device).T
        return self.mlp(self.graph_embedding(n, src, dst)).flatten()


class MIND(NodeSelector):
    """Greedy inference with the authors' pretrained policy on simple graphs.

    The default uses the framework's fixed budget. Set target_fraction=0.1
    for the authors' evaluation rule. Components smaller than this fraction
    of the original graph leave the observation, without counting as removals.
    Selection stops when the largest component falls below the threshold.
    For the Table 5 datasets, allow_self_loops=True retains loops and maps
    each to two arcs as in the authors' undirected-to-directed conversion.
    A refine_window greater than one enables a local postprocessing pass
    on blocks of that many actor decisions. The default keeps the raw policy.
    """

    def __init__(
        self,
        target_fraction: float = 0.0,
        device: str = "cpu",
        *,
        allow_self_loops: bool = False,
        refine_window: int = 1,
    ):
        if not 0 <= target_fraction <= 1:
            raise ValueError("target_fraction must lie in [0, 1]")
        if not isinstance(refine_window, int) or refine_window < 1:
            raise ValueError("refine_window must be a positive integer")
        self.refine_window = refine_window
        self.target_fraction = target_fraction
        self.allow_self_loops = allow_self_loops
        # All parameters come from the checkpoint. Avoid consuming the caller's RNG.
        with torch.device("meta"):
            policy = _Policy()
        path = Path(__file__).with_name("weights") / "mind.npz"
        with np.load(path, allow_pickle=False) as archive:
            state = {k: torch.from_numpy(archive[k]) for k in archive.files}
        policy.load_state_dict(state, strict=True, assign=True)
        self.policy = policy.to(device).eval()

    @torch.inference_mode()
    def select(self, G: nx.Graph, num_nodes: int) -> list[Any]:
        if not self.allow_self_loops or G.is_directed() or G.is_multigraph():
            require_simple_undirected(G)
        graph = G.copy()
        threshold = self.target_fraction * len(G)
        selected = []
        # Complete the last block so smaller requests have consistent prefixes.
        window = self.refine_window
        budget = ((max(0, num_nodes) + window - 1) // window) * window
        for _ in range(min(budget, len(graph))):
            if threshold:
                small = [
                    c for c in nx.connected_components(graph) if len(c) < threshold
                ]
                for component in small:
                    graph.remove_nodes_from(component)
                if not graph:
                    break
            node = list(graph)[int(self.policy(graph).argmax())]
            graph.remove_node(node)
            selected.append(node)
        if window > 1 and selected:
            return refine_prefixes(G, selected, window, threshold)[:num_nodes]
        return selected

"""CPU adaptation of structural and processual role ranking, Zhou et al. (2026)."""

from typing import Any

import networkx as nx
import numpy as np
import torch
from sklearn.decomposition import NMF
from torch import Tensor, nn

from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector
from ..utils.removal_curve import target_count


def _inputs(g: nx.Graph, roles: int, seed: int):
    """Build features and role memberships on a graph labeled 0 through n-1."""
    two_hop = {
        v: sum(
            d == 2
            for d in nx.single_source_shortest_path_length(g, v, cutoff=2).values()
        )
        for v in g
    }
    columns = [
        dict(g.degree),
        nx.average_neighbor_degree(g),
        two_hop,
        nx.clustering(g),
        nx.betweenness_centrality(g),
        nx.closeness_centrality(g),
        nx.pagerank(g, weight=None),
        dict.fromkeys(g, 1),
    ]
    x = torch.tensor([[col[v] for col in columns] for v in g], dtype=torch.float32)
    x /= x.amax(0).clamp_min(1e-10)

    # One recursive sum/mean expansion of degree and egonet edge counts.
    base = np.array(
        [(g.degree[v], g.degree[v] + n) for v, n in nx.triangles(g).items()],
        dtype=float,
    )
    adj = nx.to_scipy_sparse_array(g, weight=None, dtype=float)
    sums = adj @ base
    data = np.column_stack((base, sums, sums / base[:, 0:1].clip(min=1)))
    data /= data.max(0).clip(min=1)
    nmf = NMF(
        n_components=min(roles, *data.shape),
        init="nndsvda",
        random_state=seed,
        max_iter=1000,
        tol=1e-3,
    )
    labels = nmf.fit_transform(data).argmax(axis=1)
    used, memberships = np.unique(labels, return_inverse=True)
    role_features = torch.tensor(nmf.components_[used], dtype=x.dtype)

    edges = torch.tensor(list(g.edges), dtype=torch.long)
    faces = [(u, v, w) for u, v in g.edges for w in g[u] if w > v and w in g[v]]
    simplices = [torch.arange(len(g))[:, None], edges]
    if faces:
        simplices.append(torch.tensor(faces, dtype=torch.long))
    return x, torch.tensor(memberships, dtype=torch.long), role_features, simplices


class _Filter(nn.Module):
    """Polynomial of normalized incidence propagation, evaluated by scatter sums."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(8, 16)
        self.coef = nn.Parameter(torch.tensor([4.0, 2.0, 1.0]) / 7)

    def forward(self, x, vertices, groups, weights):
        scale = (
            torch.bincount(vertices, minlength=len(x))
            .float()
            .clamp_min(1)
            .rsqrt()[:, None]
        )
        counts = torch.bincount(groups)[:, None]
        state = self.projection(x)
        out = state * self.coef[0]
        for alpha in self.coef[1:]:
            values = (state * scale)[vertices]
            pooled = x.new_zeros((len(weights), state.size(1))).index_add(
                0, groups, values
            )
            messages = (pooled * weights / counts)[groups]
            state = torch.zeros_like(state).index_add(0, vertices, messages) * scale
            out = out + alpha * state
        return out


class _RoleRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.role_weight = nn.Linear(6, 1)
        self.member_weight = nn.Linear(8, 1)
        self.simplex_weight = nn.Linear(8, 1)
        self.filters = nn.ModuleList(_Filter() for _ in range(4))
        self.order_weight = nn.Linear(16, 1)
        self.fuse = nn.Sequential(
            nn.Linear(32, 8), nn.ReLU(), nn.Linear(8, 1), nn.Sigmoid()
        )

    def forward(self, x, roles, features, simplices):
        role_weights = self.role_weight(features).softmax(0)
        structural = self.filters[0](x, torch.arange(len(x)), roles, role_weights)
        channels = []
        for layer, indices in zip(self.filters[1:], simplices):
            members = x[indices]
            pooled = (self.member_weight(members).softmax(1) * members).sum(1)
            weights = self.simplex_weight(pooled).sigmoid()
            groups = torch.arange(len(indices)).repeat_interleave(indices.shape[1])
            channels.append(layer(x, indices.flatten(), groups, weights))
        stacked = torch.stack(channels, 1)
        processual = (stacked * self.order_weight(stacked).softmax(1)).sum(1)
        return self.fuse(torch.cat((structural, processual), 1)).flatten()


def _loss(scores: Tensor, edges: Tensor, gamma: float = 1.0) -> Tensor:
    """Equation 12 on closed neighborhoods, evaluated in log space."""
    u, v = edges.T
    log = torch.log1p(scores)
    total = log.index_add(0, u, log[v]).index_add(0, v, log[u])
    return torch.exp(-total).sum() + gamma * scores.sum()


class SPR(NodeSelector):
    """Fit an unsupervised two-branch ranker on a small unweighted graph.

    Uses a fixed maximum role count and degree-two filters. The epoch budget
    replaces the upstream per-dataset stopping rules. See docs/methods.md.
    """

    def __init__(
        self,
        epochs: int = 100,
        roles: int = 4,
        seed: int = 0,
        gamma: float = 1.0,
        lr: float = 0.01,
    ):
        if epochs < 1 or roles < 1:
            raise ValueError("epochs and roles must be positive")
        self.epochs = epochs
        self.roles = roles
        self.seed = seed
        self.gamma = gamma
        self.lr = lr

    def select(self, G: nx.Graph, num_nodes: int) -> list[Any]:
        require_simple_undirected(G)
        if num_nodes <= 0:
            return []
        nodes = list(G)
        if not G.number_of_edges():
            return nodes[:num_nodes]
        graph = nx.convert_node_labels_to_integers(G)
        inputs = _inputs(graph, self.roles, self.seed)
        edges = inputs[-1][1]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            model = _RoleRanker()
            optimizer = torch.optim.Adam(
                model.parameters(), lr=self.lr, weight_decay=1e-4
            )
            best_count = len(G) + 1
            stale = 0
            for epoch in range(self.epochs):
                optimizer.zero_grad()
                scores = model(*inputs)
                loss = _loss(scores, edges, self.gamma)
                order = scores.detach().argsort(descending=True, stable=True).tolist()
                count = target_count(graph, order)
                if count < best_count or (count == best_count and len(G) < 100):
                    best_order = order
                    best_count = count
                    stale = 0
                else:
                    stale += 1
                if stale >= 24 and epoch >= 99:
                    break
                loss.backward()
                optimizer.step()
        return [nodes[i] for i in best_order[:num_nodes]]

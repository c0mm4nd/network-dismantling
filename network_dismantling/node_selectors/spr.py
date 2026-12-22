"""CPU adaptation of structural and processual role ranking, Zhou et al. (2026)."""

from typing import Any

import networkx as nx
import numpy as np
import torch
from sklearn.decomposition import NMF
from torch import Tensor, nn

from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector
from ..utils.removal_curve import reinsert, target_count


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

    # Two recursive sum/mean expansions of degree and egonet edge counts.
    base = np.array(
        [(g.degree[v], g.degree[v] + n) for v, n in nx.triangles(g).items()],
        dtype=float,
    )
    adj = nx.to_scipy_sparse_array(g, weight=None, dtype=float)
    sums = adj @ base
    data = np.column_stack((base, sums, sums / base[:, 0:1].clip(min=1)))
    recursive = adj @ data[:, 2:]
    data = np.column_stack((data, recursive, recursive / base[:, 0:1].clip(min=1)))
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

    def __init__(self, dropout=0.0, inputs=8, hidden=16):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(inputs, hidden)
        self.coef = nn.Parameter(torch.tensor([4.0, 2.0, 1.0]) / 7)

    def initialize_polynomial(self, degree: int, alpha: float, mode: str):
        """Initialize trainable coefficients for powers zero through degree."""
        if degree < 1 or not 0 < alpha <= 1:
            raise ValueError("Expected positive degree and alpha in (0, 1]")
        powers = torch.arange(degree + 1)
        if mode == "PPR":
            coef = alpha * (1 - alpha) ** powers
            coef[-1] = (1 - alpha) ** degree
        elif mode == "NPPR":
            coef = alpha**powers
        elif mode == "Random":
            coef = 2 * torch.rand(degree + 1) - 1
        else:
            raise ValueError("Expected PPR, NPPR or Random")
        self.coef = nn.Parameter(coef.float() / coef.abs().sum())

    def project(self, x):
        return self.dropout(self.projection(self.dropout(x)))

    def vertex_channel(self, x, edges):
        # Vertex propagation uses normalized A + I. Singleton hyperedges
        # alone can never move information between neighboring vertices.
        u, v = edges.T
        degree = 1 + torch.bincount(edges.flatten(), minlength=len(x))
        scale = degree.to(x.dtype).rsqrt()[:, None]
        state = self.project(x)
        out = state * self.coef[0]
        for alpha in self.coef[1:]:
            scaled = state * scale
            state = scaled.index_add(0, u, scaled[v]).index_add(0, v, scaled[u]) * scale
            out = out + alpha * state
        return out

    def forward(self, x, vertices, groups, weights, degree=None):
        scale = (
            (torch.bincount(vertices, minlength=len(x)) if degree is None else degree)
            .float()
            .clamp_min(1)
            .rsqrt()[:, None]
        )
        counts = torch.bincount(groups)[:, None]
        state = self.project(x)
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


class _SimplexPool(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.query = nn.Linear(8, 8, bias=False)
        self.key = nn.Linear(8, 8, bias=False)
        self.pool = nn.Conv1d(size, 1, 1)

    def forward(self, x):
        similarity = self.query(x) @ self.key(x).transpose(1, 2) / x.size(-1) ** 0.5
        return self.pool(similarity.softmax(-1) @ x).squeeze(1)


def _channel_weights(width):
    return nn.Sequential(
        nn.Linear(width, width // 2), nn.ReLU(), nn.Linear(width // 2, 1)
    )


def _support_degree(indices, n):
    # Count distinct neighbours in the coalesced incidence product,
    # including the diagonal once per participating vertex.
    pairs = indices[:, :, None] * n + indices[:, None, :]
    return torch.bincount(pairs.unique() // n, minlength=n)


class _RoleRanker(nn.Module):
    def __init__(
        self, role_dropout=0.0, simplex_dropout=0.0, role_hidden=16, simplex_hidden=12
    ):
        super().__init__()
        self.filters = nn.ModuleList(
            [
                _Filter(role_dropout, 8, role_hidden),
                *[_Filter(simplex_dropout, 8, simplex_hidden) for _ in range(3)],
            ]
        )
        self.structural = nn.Sequential(
            nn.Dropout(role_dropout), nn.Linear(role_hidden, 8)
        )
        self.role_weight = nn.Sequential(nn.Linear(14, 4), nn.ReLU(), nn.Linear(4, 1))
        self.order_weight = _channel_weights(simplex_hidden)
        self.processual = nn.Sequential(
            nn.Dropout(simplex_dropout), nn.Linear(simplex_hidden, 8)
        )
        self.pool = nn.ModuleList([_SimplexPool(2), _SimplexPool(3)])
        self.simplex_weight = _channel_weights(8)
        self.fuse = nn.Sequential(
            nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1), nn.Sigmoid()
        )

    def forward(self, x, roles, features, simplices):
        logits = self.role_weight(features)
        if len(logits) > 1:
            logits = (logits - logits.mean()) / logits.std().clamp_min(1e-6)
        structural = self.filters[0](x, torch.arange(len(x)), roles, logits.softmax(0))
        channels = [self.filters[1].vertex_channel(x, simplices[1])]
        for pool, layer, indices in zip(self.pool, self.filters[2:], simplices[1:]):
            weights = self.simplex_weight(pool(x[indices]))
            groups = torch.arange(len(indices)).repeat_interleave(indices.shape[1])
            channels.append(
                layer(
                    x,
                    indices.flatten(),
                    groups,
                    weights,
                    _support_degree(indices, len(x)),
                )
            )
        stacked = torch.stack(channels, 1)
        processual = (stacked * self.order_weight(stacked).softmax(1)).sum(1)
        return self.fuse(
            torch.cat((self.structural(structural), self.processual(processual)), 1)
        ).flatten()


def _loss(scores: Tensor, edges: Tensor, gamma: float = 1.0) -> Tensor:
    """Equation 12 on closed neighborhoods, evaluated in log space."""
    u, v = edges.T
    log = torch.log1p(scores)
    total = log.index_add(0, u, log[v]).index_add(0, v, log[u])
    return torch.exp(-total).sum() + gamma * scores.sum()


class SPR(NodeSelector):
    """Fit an unsupervised two-branch ranker on a small unweighted graph.

    Filters default to a degree-two polynomial. To supply the authors'
    settings, use (degree, alpha, initialization) for each filter family.
    See benchmarks/tas.py for example configurations. Set refine=True
    for greedy reinsertion at the 1% component threshold after training.
    """

    def __init__(
        self,
        epochs: int = 100,
        roles: int = 4,
        seed: int = 0,
        gamma: float = 1.0,
        lr: float = 0.01,
        role_dropout: float = 0.0,
        simplex_dropout: float = 0.0,
        weight_decay: float = 1e-4,
        role_filter: tuple[int, float, str] | None = None,
        simplex_filter: tuple[int, float, str] | None = None,
        role_hidden: int = 16,
        simplex_hidden: int = 12,
        *,
        refine: bool = False,
    ):
        self.refine = refine
        self.role_hidden = role_hidden
        self.simplex_hidden = simplex_hidden
        if epochs < 1 or roles < 1:
            raise ValueError("epochs and roles must be positive")
        self.epochs = epochs
        self.roles = roles
        self.seed = seed
        self.gamma = gamma
        self.lr = lr
        self.role_dropout = role_dropout
        self.simplex_dropout = simplex_dropout
        self.weight_decay = weight_decay
        self.role_filter = role_filter
        self.simplex_filter = simplex_filter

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
            model = _RoleRanker(
                self.role_dropout,
                self.simplex_dropout,
                self.role_hidden,
                self.simplex_hidden,
            )
            if self.role_filter is not None:
                model.filters[0].initialize_polynomial(*self.role_filter)
            if self.simplex_filter is not None:
                for layer in model.filters[1:]:
                    layer.initialize_polynomial(*self.simplex_filter)
            optimizer = torch.optim.Adam(
                model.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
            best_count = len(G) + 1
            stale = 0
            for epoch in range(self.epochs):
                optimizer.zero_grad()
                scores = model(*inputs)
                loss = _loss(scores, edges, self.gamma)
                # Rank with dropout off so model selection sees the inference policy.
                model.eval()
                with torch.no_grad():
                    ranking = model(*inputs)
                model.train()
                order = ranking.argsort(descending=True, stable=True).tolist()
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
        if self.refine:
            best_order = self.refine_order(graph, best_order)
        return [nodes[i] for i in best_order[:num_nodes]]

    @staticmethod
    def refine_order(graph: nx.Graph, order: list[Any]) -> list[Any]:
        """Reduce the 1% target set while retaining a complete permutation.

        Compare graph-order and reverse-ranking ties on the same prefix.
        Keep the shorter feasible set first, preserving both relative orders.
        Intermediate budgets can differ from the unrefined ranking.
        """
        require_simple_undirected(graph)
        original = reinsert(graph, order)
        alternate = reinsert(graph, order, graph_order=True)
        selected = min((original, alternate), key=len)
        front = set(selected)
        return selected + [v for v in order if v not in front]

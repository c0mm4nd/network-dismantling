"""CPU adaptation of structural and processual role ranking, Zhou et al. (2026)."""

from collections.abc import Hashable
from heapq import heapify, heappop, heappush

import networkx as nx
import numpy as np
import torch
from sklearn.decomposition import NMF
from torch import Tensor, nn

from .._api import selection
from ..utils.common import require_simple_undirected
from ..utils.removal_curve import target_count
from .node_selector import NodeSelector


def _description_length(data, left, right):
    """RolX section 2.3. Lloyd-Max bins and Huffman lengths price the factors."""
    from scipy.special import kl_div

    bins = max(2, int(np.ceil(np.log2(len(data)))))
    bits = 0
    for factor in (left, right):
        values = factor.ravel()
        centers = np.linspace(values.min(), values.max(), bins)
        for _ in range(100):
            labels = np.searchsorted((centers[:-1] + centers[1:]) / 2, values)
            counts = np.bincount(labels, minlength=bins)
            updated = np.divide(
                np.bincount(labels, values, minlength=bins),
                counts,
                out=centers.copy(),
                where=counts > 0,
            )
            if np.array_equal(centers, updated):
                break
            centers = updated
        heap = counts[counts > 0].tolist()
        heapify(heap)
        while len(heap) > 1:
            merged = heappop(heap) + heappop(heap)
            bits += merged
            heappush(heap, merged)
    # RolX uses the NMF reconstruction for the divergence term.
    return bits + kl_div(data, left @ right).sum()


def _roles(data, limit, seed):
    best = None
    for rank in range(1, min(limit, *data.shape) + 1):
        if rank == 1:
            # The dominant singular vectors of a nonnegative matrix can
            # be chosen nonnegative. This solves rank one exactly.
            u, s, vt = np.linalg.svd(data, full_matrices=False)
            left = np.abs(u[:, :1]) * np.sqrt(s[0])
            right = np.abs(vt[:1]) * np.sqrt(s[0])
        else:
            nmf = NMF(
                n_components=rank,
                init="nndsvda",
                random_state=seed,
                max_iter=10000,
                tol=1e-3,
            )
            left = nmf.fit_transform(data)
            right = nmf.components_
        length = _description_length(data, left, right)
        if best is None or length < best[0]:
            best = length, left.argmax(axis=1), right
    return best[1:]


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
    labels, factors = _roles(data, roles, seed)
    used, memberships = np.unique(labels, return_inverse=True)
    role_features = torch.tensor(factors[used], dtype=x.dtype)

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

    def coefficients(self):
        # Orthogonal projection onto sum(alpha) = 1 (Supplement, Note 2).
        return self.coef + (1 - self.coef.sum()) / self.coef.numel()

    def forward(self, x, vertices, groups, logits):
        """Apply the Chebyshev recurrence on 2L-I (Supplementary Notes 1–2)."""
        # B = Dv^(-1/2) H W^(1/2) De^(-1/2), L = I - B B'.
        # The global softmax denominator cancels against the weighted
        # vertex degree. Center locally before exponentiating so that a
        # node in a low-probability role never divides by an underflowed 0.
        scores = logits[groups, 0]
        maximum = x.new_full((len(x),), -torch.inf).scatter_reduce(
            0, vertices, scores.detach(), "amax"
        )
        centered = scores - maximum[vertices]
        degree = x.new_zeros(len(x)).index_add(0, vertices, centered.exp())
        counts = torch.bincount(groups)
        incidence = (
            (centered / 2).exp() * (degree[vertices] * counts[groups]).rsqrt()
        )[:, None]

        def scaled_laplacian(state):
            pooled = x.new_zeros((len(logits), state.size(1))).index_add(
                0, groups, state[vertices] * incidence
            )
            propagated = torch.zeros_like(state).index_add(
                0, vertices, pooled[groups] * incidence
            )
            # Normalized incidence products are PSD with spectrum in [0, 1].
            return state - 2 * propagated

        coef = self.coefficients()
        previous = self.project(x)
        state = scaled_laplacian(previous)
        out = previous * coef[0] + state * coef[1]
        for alpha in coef[2:]:
            previous, state = state, 2 * scaled_laplacian(state) - previous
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
        self.role_weight = nn.Linear(14, 1)
        self.order_weight = _channel_weights(simplex_hidden)
        self.processual = nn.Sequential(
            nn.Dropout(simplex_dropout), nn.Linear(simplex_hidden, 8)
        )
        self.pool = nn.ModuleList([_SimplexPool(2), _SimplexPool(3)])
        self.simplex_weight = nn.Linear(8, 1)
        self.fuse = nn.Sequential(
            nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 1), nn.Sigmoid()
        )

    def forward(self, x, roles, features, simplices):
        logits = self.role_weight(features)
        structural = self.filters[0](x, torch.arange(len(x)), roles, logits)
        vertex = torch.arange(len(x))
        channels = [self.filters[1](x, vertex, vertex, self.simplex_weight(x))]
        for pool, layer, indices in zip(self.pool, self.filters[2:], simplices[1:]):
            weights = self.simplex_weight(pool(x[indices]))
            groups = torch.arange(len(indices)).repeat_interleave(indices.shape[1])
            channels.append(
                layer(
                    x,
                    indices.flatten(),
                    groups,
                    weights,
                )
            )
        stacked = torch.stack(channels, 1)
        processual = (stacked * self.order_weight(stacked).softmax(1)).sum(1)
        return self.fuse(
            torch.cat((self.structural(structural), self.processual(processual)), 1)
        ).flatten()


def _loss(scores: Tensor, edges: Tensor, gamma: float = 1.0) -> Tensor:
    """Equation 12 on open neighborhoods, evaluated in log space."""
    u, v = edges.T
    log = torch.log1p(scores)
    total = torch.zeros_like(log).index_add(0, u, log[v]).index_add(0, v, log[u])
    return torch.exp(-total).sum() + gamma * scores.sum()


class SPR(NodeSelector):
    """Fit an unsupervised two-branch ranker on a small unweighted graph.

    Filters default to a degree-two polynomial. To supply the authors'
    settings, use (degree, alpha, initialization) for each filter family.
    See benchmarks/tas.py for example configurations. Rank the same
    scores used to evaluate the loss, retaining the first best TAS prefix.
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
    ):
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

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Train on the input graph and return the best learned order. Requires a simple
        undirected graph.
        """
        require_simple_undirected(G)
        nodes = list(G)
        if not G.number_of_edges():
            return nodes[:budget]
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
            for _ in range(self.epochs):
                optimizer.zero_grad()
                scores = model(*inputs)
                if not torch.isfinite(scores).all():
                    raise FloatingPointError("Non-finite SPR scores")
                loss = _loss(scores, edges, self.gamma)
                # train_realworld_big.py uses the training forward pass for
                # both the loss and TAS. Ties follow torch.topk.
                order = torch.topk(scores.detach(), scores.numel()).indices.tolist()
                count = target_count(graph, order)
                # When no proper prefix is feasible (e.g. n < 100),
                # the release has no best TAS. Return the last trained ranking.
                if count == best_count == len(G):
                    best_order = order
                if count < best_count:
                    best_order = order
                    best_count = count
                    stale = 0
                else:
                    stale += 1
                if stale >= 24:
                    break
                loss.backward()
                optimizer.step()
        return [nodes[i] for i in best_order[:budget]]

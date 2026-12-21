"""Braunstein et al. (2016), three-stage dismantling, Appendix C."""

import networkx as nx
import numpy as np

from ..utils.common import require_simple_undirected
from ..utils.removal_curve import reinsert
from ..utils.trees import split_forest
from .gnd import CoreHD
from .node_selector import NodeSelector


def _update(cost, src, dst, reverse, h0, h1):
    """One parallel update of C10–C19. Rows are oriented edges, columns are times."""
    # Before time t, use h0. At t use h0, and strictly later use h1.
    early = np.minimum.accumulate(h0, axis=1)[:, :-1]
    later = np.minimum.accumulate(h1[:, :0:-1], axis=1)[:, ::-1]
    late = h0.copy()
    late[:, :-1] = np.minimum(late[:, :-1], later)
    incoming = np.column_stack((late[:, 0], early))
    base = cost.copy()
    np.add.at(base, dst, incoming)

    # At most one other neighbour may remain. Keep two minima to handle
    # excluding the recipient, including when two neighbours tie.
    delta = late[:, 1:] - early
    first = np.zeros_like(cost[:, 1:])
    np.minimum.at(first, dst, delta)
    best = delta == first[dst]
    count = np.zeros_like(first, dtype=int)
    np.add.at(count, dst, best)
    second = np.zeros_like(first)
    np.minimum.at(second, dst, np.where(best, 0, delta))

    new0 = base[src] - incoming[reverse]
    new1 = new0.copy()
    new1[:, 1:] += np.where(best[reverse] & (count[src] == 1), second[src], first[src])
    base[:, 1:] += first
    # A common additive offset leaves all choices invariant.
    offset = new1.min(1, keepdims=True)
    return new0 - offset, new1 - offset, base - base.min(1, keepdims=True)


class MinSum(NodeSelector):
    """Time-indexed min-sum, tree splitting and optional greedy reinsertion.

    Request zero nodes to obtain the complete variable-size dismantling set.
    A positive budget truncates the set or fills it by degree for compatibility.
    """

    def __init__(
        self,
        T: int = 35,
        max_iter: int = 100,
        tolerance: float = 1e-5,
        damping_factor: float = 0.5,
        tree_break_threshold_C: int = 100,
        rg_target_C: int = 100,
        enable_rg: bool = True,
        *,
        reinforcement: float = 1e-3,
        seed: int = 42,
    ):
        if (
            min(T, max_iter, tree_break_threshold_C, rg_target_C) < 1
            or not 0 < damping_factor <= 1
        ):
            raise ValueError(
                "Expected positive time, iteration and size limits and damping in (0, 1]"
            )
        self.T = T
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.damping_factor = damping_factor
        self.C1 = tree_break_threshold_C
        self.C2 = rg_target_C
        self.enable_rg = enable_rg
        self.reinforcement = reinforcement
        self.seed = seed

    def _messages(self, g):
        nodes = list(g)
        idx = {v: i for i, v in enumerate(nodes)}
        arcs = np.array([(idx[u], idx[v]) for u, v in g.edges], dtype=int)
        src, dst = np.vstack([arcs, arcs[:, ::-1]]).T
        reverse = (np.arange(len(src)) + len(arcs)) % len(src)
        noise = np.random.default_rng(self.seed).uniform(0, 1e-6, (len(g), self.T + 1))
        noise[:, 0] += 1
        h0 = np.zeros((len(src), self.T + 1))
        h1 = np.zeros_like(h0)
        field = np.zeros_like(noise)
        for step in range(self.max_iter):
            cost = noise + self.reinforcement * step * field
            a, b, field = _update(cost, src, dst, reverse, h0, h1)
            da, db = a - h0, b - h1
            h0 += self.damping_factor * da
            h1 += self.damping_factor * db
            if max(np.abs(da).max(), np.abs(db).max()) < self.tolerance:
                break
        return [nodes[i] for i in np.flatnonzero(field.argmin(axis=1) == 0)]

    def _stage1_min_sum_decycling(self, g):
        # Pendant trees need no decycling. Loopy message passing can fail to
        # converge within the budget. Complete only the unresolved core.
        core = nx.k_core(g, 2)
        if not core:
            return []
        cuts = self._messages(core)
        core.remove_nodes_from(cuts)
        return cuts + CoreHD(self.seed).decycle(core)

    def select(self, G: nx.Graph, num_nodes: int = 0) -> list:
        require_simple_undirected(G)
        if not G or num_nodes < 0:
            return []
        order = self._stage1_min_sum_decycling(G)
        forest = G.copy()
        forest.remove_nodes_from(order)
        limit = min(self.C1, self.C2) if self.enable_rg else self.C1
        order.extend(split_forest(forest, len(forest), limit))
        if self.enable_rg:
            order = reinsert(G, order + list(forest), min(1, self.C2 / len(G)))
        if num_nodes > len(order):
            removed = set(order)
            remaining = sorted(
                (v for v in G if v not in removed),
                key=G.degree.__getitem__,
                reverse=True,
            )
            order.extend(remaining[: num_nodes - len(order)])
        return order[:num_nodes] if num_nodes else order
